"""Run contact physics and render live camera images."""

import time
from collections.abc import Callable
from types import TracebackType
from typing import Self

import cv2
import mujoco
import numpy as np

from .calibration import body_pose
from .config import Config
from .perception import Frame
from .scene import CAMERA_POST_GROUP, HOME, JAW_BODIES, build, depth_camera_name

RENDER_SIZE = (640, 480)


def same_pinhole(a, b):
    return a["size"] == b["size"] and a["intrinsics"] == b["intrinsics"]


def resample(image, source_intrinsics, lens, interpolation):
    src_fx, src_fy, x0, y0 = source_intrinsics
    fx, fy, cx, cy = lens["intrinsics"]
    sx, sy = fx / src_fx, fy / src_fy
    warp = np.array([[sx, 0, cx - sx * x0], [0, sy, cy - sy * y0]])
    return cv2.warpAffine(image, warp, tuple(lens["size"]), flags=interpolation)


def align_depth(depth, depth_intrinsics, color_lens, color_from_depth):
    """Project metric depth into the rectified color image, keeping the nearest sample."""
    fx, fy, cx, cy = depth_intrinsics
    row, col = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    points = np.column_stack(((col - cx) * z / fx, (row - cy) * z / fy, z))
    x, y, z = (points @ color_from_depth[:3, :3].T + color_from_depth[:3, 3]).T
    front = z > 0
    x, y, z = x[front], y[front], z[front]
    fx, fy, cx, cy = color_lens["intrinsics"]
    col = np.rint(fx * x / z + cx)
    row = np.rint(fy * y / z + cy)
    w, h = color_lens["size"]
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    aligned = np.full((h, w), np.inf, dtype=depth.dtype)
    np.minimum.at(aligned, (row[inside].astype(int), col[inside].astype(int)), z[inside])
    aligned[np.isinf(aligned)] = 0
    return aligned


class Sim:
    def __init__(self, cfg: Config, view: bool = False, board_png: bytes | None = None) -> None:
        self.cfg = cfg
        self.model = build(cfg, board_png, simulate_depth=True)
        for name, entry in cfg.calibration.items():
            if streams := entry.get("realsense"):
                self.fit_render_fov(name, streams["color"])
                self.fit_render_fov(depth_camera_name(name), streams["depth"])
            else:
                self.fit_render_fov(name, entry)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = HOME
        self.data.ctrl[:] = HOME
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, width=RENDER_SIZE[0], height=RENDER_SIZE[1])
        self.viewer = None
        if view:
            from mujoco import viewer

            self.viewer = viewer.launch_passive(self.model, self.data)
            with self.viewer.lock():
                self.viewer.opt.geomgroup[CAMERA_POST_GROUP] = 1
                self.viewer.cam.lookat[:] = (0.19, 0, 0.08)
                self.viewer.cam.distance = 0.85
                self.viewer.cam.elevation = -35
        self.command(HOME, 0.18)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.renderer.close()
        if self.viewer:
            self.viewer.close()

    def joints(self) -> np.ndarray:
        return self.data.qpos[:6].copy()

    def gripper_in_base(self):
        return np.linalg.inv(body_pose(self.data, "base")) @ body_pose(self.data, "gripper")

    def command(
        self, q: np.ndarray, duration: float, *, check: Callable[[], None] | None = None
    ) -> None:
        self.data.ctrl[:] = q
        steps = max(1, round(duration / self.model.opt.timestep))
        if check is None:
            mujoco.mj_step(self.model, self.data, nstep=steps)
        else:
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)
                check()
        if self.viewer:
            if not self.viewer.is_running():
                raise RuntimeError("The viewer closed.")
            self.viewer.sync()
            time.sleep(duration)

    def fit_render_fov(self, name: str, lens: dict) -> None:
        # Cover all output rays before the affine resampling in render().
        w, h = lens["size"]
        fx, fy, cx, cy = lens["intrinsics"]
        aspect = RENDER_SIZE[0] / RENDER_SIZE[1]
        half_height = max((cx + .5) / (fx * aspect), (w - cx - .5) / (fx * aspect),
                          (cy + .5) / fy, (h - cy - .5) / fy)
        self.model.camera(name).fovy[:] = np.rad2deg(2 * np.arctan(half_height))

    def render_intrinsics(self, name: str) -> tuple[float, float, float, float]:
        w, h = RENDER_SIZE
        f = h / (2 * np.tan(np.deg2rad(self.model.camera(name).fovy.item()) / 2))
        return f, f, (w - 1) / 2, (h - 1) / 2

    def realsense_calibration(self, name: str) -> dict:
        entry = self.cfg.calibration.get(name)
        size = entry["size"] if entry else list(RENDER_SIZE)
        intrinsics = entry["intrinsics"] if entry else self.render_intrinsics(name)
        return {key: dict(size=list(size), intrinsics=list(intrinsics), distortion=[0.0] * 5,
                          distortion_model="none") for key in ("color", "depth")} | {
            "color_from_depth": np.eye(4).tolist(),
        }

    def render(self, name: str, lens: dict | None, *, depth: bool = False) -> np.ndarray:
        if depth:
            self.renderer.enable_depth_rendering()
        else:
            self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=name)
        image = self.renderer.render()
        if lens is None:
            return image
        return resample(image, self.render_intrinsics(name), lens,
                        cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR)

    def capture(self, name: str) -> Frame:
        entry = self.cfg.calibration.get(name)
        if entry and (streams := entry.get("realsense")):
            color_lens, depth_lens = streams["color"], streams["depth"]
            rgb = self.render(name, color_lens)
            if not same_pinhole(color_lens, entry):
                rgb = resample(rgb, color_lens["intrinsics"], entry, cv2.INTER_LINEAR)
            depth = self.render(depth_camera_name(name), depth_lens, depth=True)
            color_from_depth = np.asarray(streams["color_from_depth"])
            if not same_pinhole(depth_lens, entry) or not np.array_equal(color_from_depth, np.eye(4)):
                depth = align_depth(depth, depth_lens["intrinsics"], entry, color_from_depth)
        else:
            rgb = self.render(name, entry)
            depth = None if name == "wrist" else self.render(name, entry, depth=True)
        cam = self.data.camera(name)
        axes = cam.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        intrinsics = tuple(entry["intrinsics"]) if entry else self.render_intrinsics(name)
        return Frame(rgb, depth, intrinsics, cam.xpos.copy(), axes)

    def contacts(self, brick: str) -> set[str]:
        geom = self.model.geom(brick).id
        names = set()
        for contact in self.data.contact:
            if contact.efc_address >= 0 and geom in contact.geom:
                other = contact.geom2 if contact.geom1 == geom else contact.geom1
                names.add(self.model.body(self.model.geom_bodyid[other]).name)
        return names

    def check_hold(self, brick: str) -> None:
        if not set(JAW_BODIES) <= self.contacts(brick):
            raise RuntimeError(f"The two jaws lost contact with {brick}.")

    def on_plate(self, brick: str, plate: str) -> bool:
        obj, target = self.data.body(brick), self.data.body(plate)
        axes = target.xmat.reshape(3, 3)
        p = axes.T @ (obj.xpos - target.xpos)
        extent = np.abs(axes.T @ obj.xmat.reshape(3, 3)) @ (np.array(self.cfg.item(brick).size) / 2)
        half = np.array(self.cfg.item(plate).size) / 2
        dof = self.model.body(brick).dofadr.item()
        contacts = self.contacts(brick)
        return bool(
            np.all(np.abs(p[:2]) + extent[:2] < half[:2])
            and abs(p[2] - extent[2] - half[2]) < 0.002
            and plate in contacts
            and not contacts.intersection(JAW_BODIES)
            and np.linalg.norm(self.data.qvel[dof : dof + 6]) < 0.02
        )
