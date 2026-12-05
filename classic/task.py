"""Run one configurable sort sequence for each brick."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

import numpy as np

from .config import Config, Item
from .motion import CLOSE, OPEN, Motion, Station
from .perception import Frame, Pose, cloud, estimate


@dataclass
class Result:
    brick: str
    decision: str
    plate: str
    inspection_pixels: int


def validate_sequence(cfg: Config) -> None:
    stages = {"pick", "inspect", "place", "home"}
    if stages.intersection(cfg.waypoints):
        raise ValueError("Give each extra waypoint a unique name.")
    actions = [s for s in cfg.sequence if s != "home" and s not in cfg.waypoints]
    if actions != ["pick", "inspect", "place"]:
        raise ValueError("Use pick, inspect, and place in order.")
    carrying = False
    for action in cfg.sequence:
        if action == "pick":
            carrying = True
        elif action == "place":
            carrying = False
        elif action == "home" and carrying:
            raise ValueError("Home requires an empty gripper.")
        elif action in cfg.waypoints and not carrying:
            raise ValueError("Put transfer waypoints between pick and place.")


def sort(cfg: Config, station: Station, *, log: Callable[[str], None] = print) -> list[Result]:
    validate_sequence(cfg)
    inspect = None
    if cfg.inspector != "mock":
        module, name = cfg.inspector.split(":", 1)
        inspect = getattr(import_module(module), name)
    motion = Motion(station, cfg.speed_rad_s)
    inspection = np.array(cfg.inspection_xyz)
    results: list[Result] = []
    slot_axes: dict[str, np.ndarray] = {}

    def locate(item: Item) -> Pose:
        frames = [station.capture(name) for name in cfg.views]
        return estimate(cfg.estimator, item, frames)

    motion.home()
    for name in cfg.order:
        brick = cfg.item(name)
        for action in cfg.sequence:
            log(f"{name}  {action}")
            if action == "home":
                motion.home()
            elif action == "pick":
                pick = locate(brick)
                yaw = motion.grasp(pick, brick.size, cfg.hover_m, inspection)
                if hasattr(station, "check_hold"):
                    station.check_hold(name)
            elif action in cfg.waypoints:
                motion.go(np.array(cfg.waypoints[action]), yaw, CLOSE)
            elif action == "inspect":
                motion.go(inspection, yaw, CLOSE)
                frame = station.capture(cfg.inspection_camera)
                pixels = inspection_pixels(frame, brick, inspection)
                if hasattr(station, "check_hold"):
                    station.check_hold(name)
                decision = (
                    cfg.mock[name]
                    if inspect is None
                    else inspect(brick, frame, station.capture("wrist"))
                )
                if decision not in cfg.routes:
                    raise ValueError(f"No plate assigned to inspection result {decision!r}.")
            elif action == "place":
                plate = cfg.item(cfg.routes[decision])
                plate_pose = locate(plate)
                # Give each brick a separate slot if they share a plate.
                used = sum(r.plate == plate.name for r in results)
                width = max(max(item.size[:2]) for item in cfg.items if item.kind == "brick")
                capacity = min(len(cfg.order), int(plate.size[0] // (width + 0.012)))
                if used >= capacity:
                    raise ValueError(f"No free slot on {plate.name}.")
                slot = (used - (capacity - 1) / 2) * (width + 0.012)
                # Uniform plates have a 180-degree ambiguity. Keep the first slot direction.
                axis = plate_pose.axes[:, 0]
                first = slot_axes.setdefault(plate.name, axis.copy())
                axis = axis if axis @ first > 0 else -axis
                height = plate.size[2] / 2 + brick.size[2] / 2 + 0.020
                drop = plate_pose.center + axis * slot + plate_pose.axes[:, 2] * height
                above = drop + [0, 0, cfg.hover_m * 0.50]
                motion.go(above, yaw, CLOSE)
                motion.go(drop, yaw, CLOSE)
                motion.go(drop, yaw, OPEN, 0.35)
                motion.go(above, yaw, OPEN)
                motion.home()
                actual = locate(brick)
                if not inside_plate(actual, brick, plate_pose, plate):
                    raise RuntimeError(f"The cameras did not confirm {name} on {plate.name}.")
                if hasattr(station, "on_plate") and not station.on_plate(name, plate.name):
                    raise RuntimeError(f"{name} did not settle on {plate.name}.")
                results.append(Result(name, decision, plate.name, pixels))
    return results


def inspection_pixels(frame: Frame, brick: Item, target: np.ndarray) -> int:
    pts = cloud(frame, brick)
    # Count only brick pixels near the inspection position.
    n = int(np.count_nonzero(np.linalg.norm(pts - target, axis=1) < max(brick.size) + 0.015))
    if n < 20:
        raise RuntimeError(
            f"The inspection camera cannot see {brick.name} at the inspection point."
        )
    return n


def inside_plate(pose: Pose, brick: Item, surface: Pose, plate: Item) -> bool:
    local = surface.axes.T @ (pose.center - surface.center)
    ext = np.abs(surface.axes.T @ pose.axes) @ (np.array(brick.size) / 2)
    return bool(
        np.all(np.abs(local[:2]) + ext[:2] < np.array(plate.size[:2]) / 2)
        and abs(local[2] - ext[2] - plate.size[2] / 2) < 0.005
    )
