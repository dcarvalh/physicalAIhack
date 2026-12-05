"""Run contact physics and render live camera images."""

import time
from collections.abc import Callable
from types import TracebackType
from typing import Self

import mujoco
import numpy as np

from .calibration import body_pose
from .config import Config
from .perception import Frame
from .scene import HOME, JAW_BODIES, build


class Sim:
    def __init__(self, cfg: Config, view: bool = False, board_png: bytes | None = None) -> None:
        self.cfg = cfg
        self.model = build(cfg, board_png)
        for name, entry in cfg.calibration.items():
            # Cover all output rays before the affine resampling in capture().
            w, h = entry["size"]
            fx, fy, cx, cy = entry["intrinsics"]
            half_height = max((cx + .5) / fx * .75, (w - cx - .5) / fx * .75,
                              (cy + .5) / fy, (h - cy - .5) / fy)
            self.model.camera(name).fovy[:] = np.rad2deg(2 * np.arctan(half_height))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = HOME
        self.data.ctrl[:] = HOME
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.viewer = None
        if view:
            from mujoco import viewer

            self.viewer = viewer.launch_passive(self.model, self.data)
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

    def capture(self, name: str) -> Frame:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=name)
        rgb = self.renderer.render().copy()
        depth = None
        if name != "wrist":
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera=name)
            depth = self.renderer.render().copy()
        cam = self.data.camera(name)
        axes = cam.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        h, w = rgb.shape[:2]
        f = h / (2 * np.tan(np.deg2rad(self.model.camera(name).fovy.item()) / 2))
        intrinsics = (f, f, (w - 1) / 2, (h - 1) / 2)
        if entry := self.cfg.calibration.get(name):
            import cv2

            fx, fy, cx, cy = intrinsics = tuple(entry["intrinsics"])
            # Render the rectified pinhole image used by perception.
            warp = np.array([[fx / f, 0, cx - fx / f * (w - 1) / 2],
                             [0, fy / f, cy - fy / f * (h - 1) / 2]])
            size = tuple(entry["size"])
            rgb = cv2.warpAffine(rgb, warp, size)
            if depth is not None:
                depth = cv2.warpAffine(depth, warp, size, flags=cv2.INTER_NEAREST)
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
