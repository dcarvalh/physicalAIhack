"""Plan vertical grasps for the five arm joints. The sixth motor drives the jaw."""

from collections.abc import Iterator
from typing import Protocol

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .perception import Frame, Pose
from .scene import HOME

OPEN = 0.50
CLOSE = -0.045
INTERVAL = 0.02


def joint_targets(start: np.ndarray, target: np.ndarray, speed: float) -> Iterator[np.ndarray]:
    # Smooth start and stop. Limit the peak speed of each joint.
    delta = target - start
    steps = max(1, int(np.ceil(1.5 * np.max(np.abs(delta)) / (speed * INTERVAL))))
    for i in range(1, steps + 1):
        t = i / steps
        yield start + delta * t * t * (3 - 2 * t)


class Station(Protocol):
    model: mujoco.MjModel

    def capture(self, name: str) -> Frame: ...
    def joints(self) -> np.ndarray: ...
    def command(self, q: np.ndarray, duration: float) -> None: ...


class Motion:
    def __init__(self, station: Station, speed: float) -> None:
        self.station = station
        self.speed = speed
        self.probe = mujoco.MjData(station.model)

    def ik(self, center: np.ndarray, yaw: float, jaw: float, seed: np.ndarray) -> np.ndarray:
        rz = Rotation.from_euler("z", yaw).as_matrix()
        target = rz @ np.diag([-1.0, 1.0, -1.0])
        # The fixed jaw is offset from the middle of the open gripper.
        point = center + rz @ np.array([-0.024, 0.0, -0.002])
        model = self.station.model
        lo, hi = model.actuator_ctrlrange[:5].T

        def residual(q: np.ndarray) -> np.ndarray:
            self.probe.qpos[:5] = q
            mujoco.mj_kinematics(model, self.probe)
            tip = self.probe.site("tool")
            angle = Rotation.from_matrix(target.T @ tip.xmat.reshape(3, 3)).as_rotvec()
            return np.r_[tip.xpos - point, 0.1 * angle]

        fit = least_squares(residual, seed[:5].clip(lo, hi), bounds=(lo, hi), gtol=1e-10)
        if np.linalg.norm(fit.fun[:3]) > 0.0015 or np.linalg.norm(fit.fun[3:]) > 0.003:
            raise ValueError(
                f"No vertical grasp at {center.round(3)} with yaw {np.rad2deg(yaw):.1f}."
            )
        return np.r_[fit.x, jaw]

    def move(self, target: np.ndarray, hold: float = 0.12) -> None:
        for q in joint_targets(self.station.joints(), target, self.speed):
            self.station.command(q, INTERVAL)
        self.station.command(target, hold)

    def home(self) -> None:
        self.move(HOME)

    def grasp(self, pose: Pose, size: list[float], hover: float, inspection: np.ndarray) -> float:
        if pose.axes[2, 2] < 0.97 or min(size[:2]) > 0.032:
            raise ValueError("This grasp needs a flat brick with a short side of 32 mm or less.")
        narrow = pose.axes[:, int(size[1] < size[0])]
        yaw = np.arctan2(narrow[1], narrow[0])
        above = pose.center + [0, 0, hover]
        start = self.station.joints()
        options = []
        angles = [yaw, yaw + np.pi]
        if np.isclose(size[0], size[1]):
            angles.extend([yaw + np.pi / 2, yaw - np.pi / 2])
        for angle in angles:
            try:
                approach = self.ik(above, angle, OPEN, start)
                descend = self.ik(pose.center, angle, OPEN, approach)
                self.ik(inspection, angle, CLOSE, approach)
            except ValueError:
                continue
            cost = np.linalg.norm(approach[:5] - start[:5])
            options.append((cost, angle, approach, descend))
        if not options:
            raise ValueError("No grasp can reach the brick and inspection point.")
        _, angle, approach, descend = min(options, key=lambda o: o[0])
        self.move(approach)
        self.move(descend)
        descend[-1] = CLOSE
        self.move(descend, 0.35)
        approach[-1] = CLOSE
        self.move(approach)
        return angle

    def go(self, center: np.ndarray, yaw: float, jaw: float, hold: float = 0.12) -> None:
        self.move(self.ik(center, yaw, jaw, self.station.joints()), hold)
