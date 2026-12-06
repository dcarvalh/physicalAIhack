"""Record one pick and place episode with a calibrated SO-101 leader."""

import argparse
import math
import os
import select
import sys
import termios
import time
import tty
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np
from so101_joints import JOINTS


def joint_vector(values):
    vector = np.array([values[key] for key in JOINTS], dtype=np.float32)
    if (
        vector.shape != (6,)
        or not np.isfinite(vector).all()
        or (abs(vector) > 100).any()
        or vector[-1] < 0
    ):
        raise ValueError("Check the six calibrated joint values and their units.")
    return vector


@contextmanager
def terminal_keys():
    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        raise RuntimeError("Open this program in an interactive terminal.")
    previous = termios.tcgetattr(fd)

    def poll():
        if not select.select([fd], [], [], 0)[0]:
            return ""
        key = os.read(fd, 1)
        return key.decode("ascii", errors="ignore").lower() if key else "x"

    try:
        tty.setcbreak(fd)
        yield poll
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def collect(station, leader, episode, fps, poll, wait=time.sleep, idle=None, task=None):
    """Record the observation before each action. Pause both at inspection."""
    pick_only = bool(task and task.get("task") == "pick")
    if pick_only:
        from planner import DISTRACTOR_TOLERANCE_M, PRESENTATION_TOLERANCE_M

    stage = "ready"
    other_starts = None
    last_action = None
    try:
        if task:
            print(
                f"Pick the {task['brick_color']} brick. Use the {task.get('inspection_camera', 'side')} camera for inspection.",
                flush=True,
            )
            if task.get("inspection_xyz") is not None:
                print(
                    f"Hold the brick at {task['inspection_xyz']} metres for inspection.",
                    flush=True,
                )
        print(
            "s = start pick, i = confirm presentation and save, x = discard" if pick_only else
            "s = start pick, i = hold for inspection, r = start place, f = finish, x = discard",
            flush=True,
        )
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Use a positive recording rate.")
        while True:
            tick = time.monotonic()
            key = poll()
            if key == "x":
                episode.abort()
                return None
            if key == "s" and stage == "ready":
                stage = "pick"
                started = tick
                print("Recording pick.", flush=True)
            elif key == "i" and stage == "pick" and not pick_only:
                stage = "inspect"
                print(
                    "Holding the last target. Inspect the part, then press r.",
                    flush=True,
                )
            elif key == "r" and stage == "inspect":
                stage = "place"
                destination = f" on the {task['plate_color']} plate" if task else ""
                print(f"Recording place. Put the brick{destination}.", flush=True)
            elif key == "f" and stage == "place":
                return episode.finish()

            if stage in ("pick", "place"):
                state, images, truth = station.read()
                timestamp = time.monotonic() - started
                if pick_only:
                    others = truth["other_bricks_xyz_wxyz"][:, :3]
                    if other_starts is None:
                        other_starts = others.copy()
                    travel = np.linalg.norm(others - other_starts, axis=1)
                    if not np.all(travel <= DISTRACTOR_TOLERANCE_M):
                        print("Discarded. A distractor moved more than 12 mm.", flush=True)
                        episode.abort()
                        return None
                    if key == "i":
                        distance = np.linalg.norm(truth["brick_xyz_wxyz"][:3] - task["inspection_xyz"])
                        if not distance <= PRESENTATION_TOLERANCE_M:
                            print(f"Discarded. The brick is {distance:.3f} m from the inspection point.", flush=True)
                            episode.abort()
                            return None
                        episode.add("pick", state, last_action, images, timestamp, truth)
                        path = episode.finish()
                        print(f"Saved {path}.", flush=True)
                        return path
                action = joint_vector(leader.get_action())
                sent = station.step_normalized(action)
                last_action = action if sent is None else sent
                episode.add(
                    stage,
                    state,
                    last_action,
                    images,
                    timestamp,
                    truth,
                )
            elif idle is not None:
                idle()
            wait(max(0, tick + 1 / fps - time.monotonic()))
    except BaseException:
        episode.abort()
        raise


def add_leader_args(parser):
    parser.add_argument("--leader-port", help="Serial port of the SO-101 leader")
    parser.add_argument(
        "--leader-id", help="LeRobot calibration ID of the SO-101 leader"
    )


def make_arm(kind, port, device_id, **settings):
    if not port or not device_id:
        raise ValueError(f"Supply --{kind}-port and --{kind}-id.")
    group = "teleoperators" if kind == "leader" else "robots"
    base = f"lerobot.{group}"
    # The workshop uses so101_leader and so101_follower. New releases use so_leader and so_follower.
    legacy = f"{base}.so101_{kind}"
    try:
        module = import_module(legacy)
    except ModuleNotFoundError as error:
        if error.name != legacy:
            raise
        module = import_module(f"{base}.so_{kind}")
    name = f"SO101{kind.title()}"
    config = getattr(module, name + "Config")(
        port=port, id=device_id, use_degrees=False, **settings
    )
    return getattr(module, name)(config)


def connect_calibrated(stack, device):
    if not device.calibration:
        raise RuntimeError("No saved calibration for this arm ID.")
    # A connection can fail after the serial port opens.
    stack.callback(lambda: device.disconnect() if device.is_connected else None)
    device.connect(calibrate=False)
    if not device.is_calibrated:
        raise RuntimeError("Motor calibration does not match the saved file.")
    return device


def run_sim_teleop(sim, args, metadata, idle=None):
    from record import Episode

    with ExitStack() as stack:
        poll = stack.enter_context(terminal_keys())
        leader = connect_calibrated(
            stack, make_arm("leader", args.leader_port, args.leader_id)
        )
        metadata = {**metadata, "source": "sim-teleop", "leader_id": args.leader_id, "task": args.task}
        episode = Episode(args.output, metadata)
        return collect(sim, leader, episode, args.fps, poll, idle=idle, task=metadata)


def camera_calibration(intr, output_size, serial, depth_scale):
    """Describe the color camera to which the D415 depth image is aligned."""
    width, height = output_size
    sx, sy = width / intr.width, height / intr.height
    return {
        "serial": serial,
        "depth_scale_m": depth_scale,
        "distortion_model": str(intr.model),
        "distortion_coefficients": list(intr.coeffs),
        "native": {
            "width": intr.width,
            "height": intr.height,
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.ppx,
            "cy": intr.ppy,
        },
        "output": {
            "width": width,
            "height": height,
            "fx": intr.fx * sx,
            "fy": intr.fy * sy,
            "cx": (intr.ppx + 0.5) * sx - 0.5,
            "cy": (intr.ppy + 0.5) * sy - 0.5,
        },
    }


class RealStation:
    def __init__(self, stack, args):
        import pyrealsense2 as rs
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        self.output_size = (args.width, args.height)
        self.wrist_size = (args.wrist_width, args.wrist_height)
        self.calibration = {}
        self.streams = {}
        for name, serial in [
            ("side", args.side_serial),
            ("overhead", args.overhead_serial),
        ]:
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, *self.output_size, rs.format.rgb8, 30)
            cfg.enable_stream(rs.stream.depth, *self.output_size, rs.format.z16, 30)
            if self.output_size != (640, 480) and not cfg.can_resolve(
                rs.pipeline_wrapper(pipe)
            ):
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            profile = pipe.start(cfg)
            stack.callback(pipe.stop)
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            intr = (
                profile.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics()
            )
            self.calibration[name] = camera_calibration(
                intr, self.output_size, serial, scale
            )
            self.streams[name] = (pipe, rs.align(rs.stream.color), scale)
        device = (
            int(args.wrist_device)
            if args.wrist_device.isdecimal()
            else args.wrist_device
        )
        # The USB driver keeps the latest RGB frame available during inspection.
        for width, height in dict.fromkeys([self.wrist_size, (640, 480)]):
            config = OpenCVCameraConfig(
                index_or_path=device, width=width, height=height, fps=30
            )
            self.wrist = OpenCVCamera(config)
            try:
                self.wrist.connect()
            except RuntimeError:
                if self.wrist.is_connected:
                    self.wrist.disconnect()
                if (width, height) == (640, 480):
                    raise
                continue
            stack.callback(self.wrist.disconnect)
            break
        self.wrist.async_read(timeout_ms=1500)
        follower = make_arm(
            "follower",
            args.follower_port,
            args.follower_id,
            max_relative_target=args.max_relative_target,
        )
        self.arm = connect_calibrated(stack, follower)

    def read(self):
        import cv2

        images = {}
        for name, (pipe, align, scale) in self.streams.items():
            frames = align.process(pipe.wait_for_frames(1500))
            rgb, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not rgb or not depth:
                raise RuntimeError(f"Missing RGB or depth frame from {name}.")
            images[name + "_rgb"] = np.asanyarray(rgb.get_data()).copy()
            images[name + "_depth"] = (
                np.asanyarray(depth.get_data()).astype(np.float32) * scale
            )
        images["wrist_rgb"] = self.wrist.async_read(timeout_ms=1500)
        for name, image in images.items():
            size = self.wrist_size if name == "wrist_rgb" else self.output_size
            if image.shape[1::-1] != size:
                interpolation = (
                    cv2.INTER_NEAREST_EXACT
                    if name.endswith("_depth")
                    else cv2.INTER_AREA
                )
                images[name] = cv2.resize(image, size, interpolation=interpolation)
        return joint_vector(self.arm.get_observation()), images, None

    def step_normalized(self, action):
        target = dict(zip(JOINTS, map(float, action), strict=True))
        return joint_vector(self.arm.send_action(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_leader_args(parser)
    parser.add_argument("--follower-port", required=True)
    parser.add_argument("--follower-id", required=True)
    parser.add_argument("--side-serial", required=True)
    parser.add_argument("--overhead-serial", required=True)
    parser.add_argument("--wrist-device", required=True)
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=5,
        help="Maximum change from the measured position per command, in normalized units",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--wrist-width", type=int, help="Default is --width")
    parser.add_argument("--wrist-height", type=int, help="Default is --height")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--brick-color", required=True)
    parser.add_argument("--plate-color", required=True)
    parser.add_argument(
        "--inspection-camera", choices=["side", "overhead"], default="side"
    )
    parser.add_argument(
        "--inspection",
        dest="inspection_xyz",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Inspection point in metres relative to the arm base",
    )
    args = parser.parse_args()
    args.wrist_width = args.width if args.wrist_width is None else args.wrist_width
    args.wrist_height = args.height if args.wrist_height is None else args.wrist_height
    if min(args.width, args.height, args.wrist_width, args.wrist_height) <= 0:
        parser.error("Use a positive image width and height.")
    if not args.leader_port or not args.leader_id:
        parser.error("Supply --leader-port and --leader-id.")
    if Path(args.leader_port).resolve() == Path(args.follower_port).resolve():
        parser.error("Use a different port for each arm.")
    if args.side_serial == args.overhead_serial:
        parser.error("Use two different D415 serial numbers.")
    if not 0 < args.max_relative_target <= 100 or not 1 <= args.fps <= 30:
        parser.error("Use a target limit in (0, 100] and 1 to 30 FPS.")
    if args.inspection_xyz is not None and not np.isfinite(args.inspection_xyz).all():
        parser.error("Use finite inspection coordinates.")
    from record import Episode

    metadata = {
        k: getattr(args, k)
        for k in (
            "brick_color",
            "plate_color",
            "inspection_camera",
            "inspection_xyz",
            "fps",
            "leader_id",
            "follower_id",
            "width",
            "height",
            "wrist_width",
            "wrist_height",
            "side_serial",
            "overhead_serial",
            "wrist_device",
            "max_relative_target",
        )
    }
    metadata["source"] = "real-teleop"
    with ExitStack() as stack:
        poll = stack.enter_context(terminal_keys())
        leader = connect_calibrated(
            stack, make_arm("leader", args.leader_port, args.leader_id)
        )
        station = RealStation(stack, args)
        metadata["d415_calibration"] = station.calibration
        path = collect(
            station,
            leader,
            Episode(args.output, metadata),
            args.fps,
            poll,
            task=metadata,
        )
        print(f"Saved {path}." if path else "Episode discarded.")


if __name__ == "__main__":
    main()
