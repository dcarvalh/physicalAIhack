"""Connect the station to a calibrated SO-101, two D415 cameras, and a USB camera."""

import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import mujoco
import numpy as np

from .calibration import body_pose, matrix, transform
from .config import Camera, Config
from .motion import CLOSE, OPEN
from .perception import Frame
from .scene import JOINTS, build


@dataclass
class MotorMap:
    signs: list[int]
    zero_deg: list[float]
    gripper_range_rad: list[float]

    def __post_init__(self) -> None:
        if (
            len(self.signs) != 5
            or not set(self.signs) <= {-1, 1}
            or np.shape(self.zero_deg) != (5,)
            or not np.isfinite(self.zero_deg).all()
            or np.shape(self.gripper_range_rad) != (2,)
            or not np.isfinite(self.gripper_range_rad).all()
            or self.gripper_range_rad[1] <= self.gripper_range_rad[0]
        ):
            raise ValueError("Check the five motor signs, offsets, and measured jaw range.")

    def from_driver(self, obs: Mapping[str, float]) -> np.ndarray:
        arm = np.array([obs[f"{name}.pos"] for name in JOINTS[:5]])
        q = np.deg2rad((arm - self.zero_deg) * self.signs)
        jaw = np.interp(obs["gripper.pos"], [0, 100], self.gripper_range_rad)
        return np.r_[q, jaw]

    def to_driver(self, q: np.ndarray) -> dict[str, float]:
        arm = np.rad2deg(q[:5]) * self.signs + self.zero_deg
        jaw = np.interp(q[5], self.gripper_range_rad, [0, 100])
        return {f"{name}.pos": float(v) for name, v in zip(JOINTS, [*arm, jaw])}


class Hardware:
    def __init__(self, cfg: Config, calibrating: bool = False) -> None:
        self.cfg = cfg
        self.settings = cfg.hardware
        if not self.settings:
            raise ValueError("Add measured station settings in the hardware table. See README.md.")
        self.units = MotorMap(**self.settings["motors"])
        low, high = self.units.gripper_range_rad
        if not low <= CLOSE < OPEN <= high:
            raise ValueError("The requested jaw commands exceed the measured gripper range.")
        self.calibrating = calibrating
        self.extrinsics = {name: cam for name, cam in cfg.cameras.items() if name != "wrist"}
        if not (calibrating or cfg.calibration):
            self.extrinsics = {name: Camera(**cam) for name, cam in self.settings["cameras"].items()}
        names = set(cfg.cameras) - {"wrist"}
        serials = self.settings["serials"]
        if (
            set(serials) != names
            or len(set(serials.values())) != len(names)
            or set(self.extrinsics) != names
        ):
            raise ValueError("Supply a serial number and a measured pose for each tripod camera.")
        self.model = build(cfg)
        self.probe = mujoco.MjData(self.model)
        self.stack = ExitStack()
        self.streams = {}

    def __enter__(self) -> Self:
        import cv2
        import pyrealsense2 as rs
        from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
        from lerobot.robots.so_follower.so_follower import SO101Follower

        with ExitStack() as cleanup:
            for name, serial in self.settings["serials"].items():
                pipe, setup = rs.pipeline(), rs.config()
                setup.enable_device(str(serial))
                setup.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                setup.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                profile = pipe.start(setup)
                cleanup.callback(pipe.stop)
                scale = profile.get_device().first_depth_sensor().get_depth_scale()
                self.streams[name] = (pipe, rs.align(rs.stream.color), scale)
            self.wrist = cv2.VideoCapture(self.settings["wrist_device"])
            cleanup.callback(self.wrist.release)
            if not self.wrist.isOpened():
                raise RuntimeError("Cannot open the wrist camera.")
            self.arm = SO101Follower(
                SO101FollowerConfig(
                    port=self.settings["port"], id=self.settings["robot_id"], use_degrees=True
                )
            )
            self.arm.connect(calibrate=False)
            cleanup.callback(self.arm.disconnect)
            if not self.arm.is_calibrated:
                raise RuntimeError("The SO-101 motor calibration does not match the saved file.")
            self.stack = cleanup.pop_all()
        return self

    def __exit__(
        self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stack.close()

    def joints(self) -> np.ndarray:
        return self.units.from_driver(self.arm.get_observation())

    def realsense_calibration(self, name: str) -> dict:
        import pyrealsense2 as rs

        pipe, _, _ = self.streams[name]
        profile = pipe.get_active_profile()
        color = profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        result = {}
        for key, stream in (("color", color), ("depth", depth)):
            intr = stream.get_intrinsics()
            result[key] = dict(size=[intr.width, intr.height],
                               intrinsics=[intr.fx, intr.fy, intr.ppx, intr.ppy],
                               distortion=list(intr.coeffs), distortion_model=str(intr.model))
        extr = depth.get_extrinsics_to(color)
        # librealsense returns the rotation in column-major order.
        rotation = np.array(extr.rotation).reshape((3, 3), order="F")
        result["color_from_depth"] = transform(rotation, extr.translation).tolist()
        return result

    def gripper_in_base(self):
        self.probe.qpos[:6] = self.joints()
        mujoco.mj_kinematics(self.model, self.probe)
        return np.linalg.inv(body_pose(self.probe, "base")) @ body_pose(self.probe, "gripper")

    def command(self, q: np.ndarray, duration: float) -> None:
        if not np.isfinite(q).all():
            raise ValueError("The joint command must be finite.")
        self.arm.send_action(self.units.to_driver(q))
        time.sleep(duration)
        if duration >= 0.10 and np.max(np.abs(self.joints()[:5] - q[:5])) > np.deg2rad(8):
            raise RuntimeError("The arm did not reach its commanded waypoint.")

    def capture(self, name: str) -> Frame:
        import cv2
        import pyrealsense2 as rs

        if name == "wrist":
            # Flush old USB frames after an operator moves the wrist.
            for _ in range(5):
                self.wrist.grab()
            ok, image = self.wrist.read()
            if not ok:
                raise RuntimeError("No wrist camera image.")
            self.probe.qpos[:6] = self.joints()
            mujoco.mj_kinematics(self.model, self.probe)
            mujoco.mj_camlight(self.model, self.probe)
            cam = self.probe.camera(name)
            axes = cam.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            entry = self.cfg.calibration.get(name)
            if entry:
                if list(image.shape[1::-1]) != entry["size"]:
                    raise ValueError("The wrist image size differs from the calibration.")
                intrinsics = tuple(entry["intrinsics"])
                image = cv2.undistort(image, matrix(intrinsics), np.array(entry["distortion"]))
            elif self.calibrating:
                intrinsics = (1, 1, 0, 0)  # Unused while collecting raw wrist images.
            else:
                intrinsics = tuple(self.settings["wrist_intrinsics"])
            return Frame(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                None,
                intrinsics,
                cam.xpos.copy(),
                axes,
            )
        pipe, align, scale = self.streams[name]
        # Discard the buffered frame. Use a frame taken after the last move.
        pipe.wait_for_frames(3000)
        pair = align.process(pipe.wait_for_frames(3000))
        color, depth = pair.get_color_frame(), pair.get_depth_frame()
        if not color or not depth:
            raise RuntimeError(f"No aligned RGB-D frame from {name}.")
        intr = color.profile.as_video_stream_profile().get_intrinsics()
        rgb = np.asanyarray(color.get_data()).copy()
        z = np.asanyarray(depth.get_data()).astype(np.float32) * scale
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        entry = self.cfg.calibration.get(name)
        output_k = k
        if entry:
            if entry["size"] != [intr.width, intr.height]:
                raise ValueError(f"The stream size differs from the calibration for {name}.")
            output_k = matrix(entry["intrinsics"])
        if np.any(intr.coeffs) or not np.allclose(k, output_k):
            if np.any(intr.coeffs) and intr.model not in (
                rs.distortion.brown_conrady,
                rs.distortion.modified_brown_conrady,
            ):
                raise ValueError(f"Unsupported color distortion model on {name}.")
            maps = cv2.initUndistortRectifyMap(
                k, np.array(intr.coeffs), None, output_k, (intr.width, intr.height), cv2.CV_32FC1
            )
            rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            z = cv2.remap(z, *maps, cv2.INTER_NEAREST)
        cam = self.extrinsics[name]
        return Frame(
            rgb, z, (output_k[0, 0], output_k[1, 1], output_k[0, 2], output_k[1, 2]), np.array(cam.xyz), cam.optical_axes()
        )
