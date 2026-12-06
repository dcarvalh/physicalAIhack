"""Run a trained SmolVLA, Pi0.5, ACT, G0.5, or NAT VLA checkpoint.

Use the LeRobot version from training. See README.md for runtime setup.
Close any Studio runtime/teleop session first (it holds the arm port and the cameras).

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  M=~/vla-runs/<run>/checkpoints/<step>/pretrained_model

  # 1) offline check, no hardware: policy vs recorded actions on one episode
  $PY src/vla/run_policy.py --model $M --replay ~/vla-data/present_v1 --episode 0
  # 2) robot + cameras connected, actions printed but NOT sent
  $PY src/vla/run_policy.py --model $M --dry-run --duration 10
  # 3) real run (Ctrl+C stops; torque stays on so the arm holds its pose)
  $PY src/vla/run_policy.py --model $M --duration 40

Images are captured at 1280x720 like Studio and resized with common.resize_frame to the
training size stored in vla_meta.json, so live frames match the training frames.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CAMERAS,
    DEFAULT_SIZE,
    IMAGE_PREFIX,
    TASK_PRESENT,
    dataset_camera_keys,
    read_meta,
    resize_frame,
)

FOLLOWER_SERIAL = "5B8E115559"
SIDE_REALSENSE_SERIAL = "243722061698"           # "table side camera" (RealSense driver in Studio)
OVERHEAD_USB_SERIAL = "344223022170"   # "overhead camera " (D415 opened as plain USB/V4L2 in Studio)
WRIST_USB_SERIAL = "USB2.0_CAM1"        # "end effector cam"
COLOR_FORMATS = {b"YUYV", b"MJPG"}      # D415 colour node offers YUYV; depth is Z16, IR is GREY/UYVY
CAPTURE = {"width": 1280, "height": 720, "fps": 30}  # Same as the Studio recordings.
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_policy(model_dir: Path, device: str, rename_map: dict, n_action_steps: int = 0):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(model_dir)
    cfg.device = device
    post_overrides = {}
    if n_action_steps:
        limit = cfg.horizon - cfg.n_obs_steps + 1 if cfg.type == "diffusion" else cfg.chunk_size
        if not 1 <= n_action_steps <= limit:
            raise ValueError(f"--n-action-steps must be between 1 and {limit}")
        rtc_steps = getattr(cfg, "rtc_steps", 0)
        if rtc_steps and not rtc_steps <= n_action_steps <= cfg.chunk_size - rtc_steps:
            raise ValueError(f"--n-action-steps must be between {rtc_steps} and {cfg.chunk_size - rtc_steps} "
                             "with this checkpoint's RTC settings")
        cfg.n_action_steps = n_action_steps
        if cfg.type == "g05" and cfg.use_stepwise_action_norm:
            post_overrides["g05_stepwise_unnormalizer"] = {"n_action_steps": n_action_steps}
    policy_cls = get_policy_class(cfg.type)
    if cfg.type == "diffusion":
        # The saved policy contains the complete vision backbone.
        cfg.pretrained_backbone_weights = None
        policy = policy_cls.from_pretrained(model_dir, config=cfg, strict=True)
    else:
        policy = policy_cls.from_pretrained(model_dir, config=cfg)
    policy.to(device).eval()
    overrides = {"device_processor": {"device": device}}
    if rename_map:
        overrides["rename_observations_processor"] = {"rename_map": rename_map}
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(model_dir), preprocessor_overrides=overrides, postprocessor_overrides=post_overrides
    )
    return policy, pre, post


def ds_features(cameras, size):
    names = [f"{j}.pos" for j in JOINTS]
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": names},
             "action": {"dtype": "float32", "shape": (6,), "names": names}}
    for c in cameras:
        feats[IMAGE_PREFIX + c] = {"dtype": "video", "shape": (size[1], size[0], 3),
                                   "names": ["height", "width", "channels"]}
    return feats


def find_one(pattern: str, what: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        sys.exit(f"{what} not found ({pattern})")
    return hits[0]


def _v4l_formats(dev: str) -> set[bytes]:
    """Pixel formats a V4L2 node can capture (VIDIOC_ENUM_FMT); empty for metadata nodes."""
    import fcntl
    import os
    import struct

    vidioc_enum_fmt = 0xC0405602  # _IOWR('V', 2, struct v4l2_fmtdesc), 64 bytes
    fmts = set()
    try:
        fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return fmts
    try:
        for i in range(32):
            buf = bytearray(struct.pack("II", i, 1) + bytes(56))  # index, V4L2_BUF_TYPE_VIDEO_CAPTURE
            try:
                fcntl.ioctl(fd, vidioc_enum_fmt, buf)
            except OSError:
                break
            fmts.add(bytes(buf[44:48]))
    finally:
        os.close(fd)
    return fmts


def find_color_node(usb_serial: str, what: str) -> str:
    """The /dev/videoN colour node of the USB camera with this serial.

    /dev/v4l/by-id/*-video-index0 is ambiguous for a D415 (depth and colour interfaces both have an
    index-0 node, and udev points the link at whichever registered last), so match the USB serial in
    sysfs and pick the node that can capture YUYV or MJPG.
    """
    hits = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        usb_dev = (node / "device").resolve().parent
        serial = usb_dev / "serial"
        if serial.exists() and serial.read_text().strip() == usb_serial:
            dev = f"/dev/{node.name}"
            if _v4l_formats(dev) & COLOR_FORMATS:
                hits.append(dev)
    if not hits:
        sys.exit(f"{what}: no colour video node for USB serial {usb_serial} (unplugged, or held by Studio?)")
    return hits[0]


def camera_configs(cameras) -> dict:
    """LeRobot camera configs for our cameras, each found by its serial (shared with camera_check.py)."""
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.cameras.realsense import RealSenseCameraConfig

    V4L2 = Cv2Backends.V4L2  # with a bare /dev/videoN, CAP_ANY picks FFMPEG, which can't set size/fps
    cams = {}
    if "overhead" in cameras:
        cams["overhead"] = OpenCVCameraConfig(
            index_or_path=Path(find_color_node(OVERHEAD_USB_SERIAL, "overhead camera")), backend=V4L2, **CAPTURE)
    if "wrist" in cameras:
        cams["wrist"] = OpenCVCameraConfig(
            index_or_path=Path(find_color_node(WRIST_USB_SERIAL, "wrist camera")), fourcc="MJPG", backend=V4L2,
            **CAPTURE)
    if "side" in cameras:
        cams["side"] = RealSenseCameraConfig(serial_number_or_name=SIDE_REALSENSE_SERIAL, **CAPTURE)
    return cams


def make_robot(cameras, port: str | None, max_rel: float, release_torque: bool):
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.utils import make_robot_from_config

    cams = camera_configs(cameras)
    port = port or find_one(f"/dev/serial/by-id/*{FOLLOWER_SERIAL}*", "follower arm")
    # Per-step cap on |target - present| for the arm joints. Demos stay < 25; gripper uncapped so it
    # can still squeeze a brick.
    cap = {j: max_rel for j in JOINTS[:-1]} | {"gripper": 100.0}
    cfg = SOFollowerRobotConfig(
        port=port, id="follower", cameras=cams, use_degrees=False,  # Studio records normalized units
        max_relative_target=cap if max_rel > 0 else None,
        disable_torque_on_disconnect=release_torque)
    return make_robot_from_config(cfg)


def infer(policy, pre, post, obs: dict, feats: dict, device: str, task: str):
    from lerobot.policies.utils import build_inference_frame, make_robot_action

    frame = build_inference_frame(obs, torch.device(device), feats, task=task, robot_type="so101_follower")
    with torch.inference_mode():
        output = policy.select_action(pre(frame))
        action = post(output["action"] if isinstance(output, Mapping) else output)
    return make_robot_action(action, feats)


def replay(args, policy, pre, post, meta, feats, device, task, size):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/replay", root=Path(args.replay).expanduser(), episodes=[args.episode])
    source_keys = dataset_camera_keys(ds.meta.features)
    n = len(ds) if not args.max_frames else min(len(ds), args.max_frames)
    pred, true, lat = [], [], []
    for i in range(n):
        it = ds[i]
        obs = {f"{j}.pos": float(v) for j, v in zip(JOINTS, it["observation.state"])}
        for c in meta["cameras"]:
            img = (it[source_keys[c]].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            obs[c] = resize_frame(img, size)
        t = time.perf_counter()
        a = infer(policy, pre, post, obs, feats, device, task)
        lat.append(time.perf_counter() - t)
        pred.append([a[f"{j}.pos"] for j in JOINTS])
        true.append(it["action"].numpy())
        if i % 50 == 0:
            print(f"frame {i}/{n}  pred {np.round(pred[-1], 1)}  true {np.round(true[-1], 1)}  "
                  f"{lat[-1] * 1000:.0f} ms", flush=True)
    err = np.abs(np.array(pred) - np.array(true))
    lat = np.array(lat) * 1000
    per_joint = {j: round(float(e), 2) for j, e in zip(JOINTS, err.mean(0))}
    print(f"\nOpen-loop MAE (normalized units) per joint {per_joint}  overall {err.mean():.2f}")
    print(f"Latency ms: median {np.median(lat):.1f}, p95 {np.percentile(lat, 95):.1f}, max {lat.max():.1f} "
          f"(max = new action chunk)")


class VideoRecorder:
    """Writes the camera views side by side (as the policy sees them) to one MP4, in a background thread
    so encoding never delays the control loop. Frames are dropped (and counted) if the writer falls behind."""

    def __init__(self, path: Path, cameras, size, fps: int):
        import queue
        import threading

        import cv2

        self.cv2, self.cameras = cv2, list(cameras)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        w, h = size[0] * len(self.cameras), size[1]
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self.writer.isOpened():
            sys.exit(f"cannot open video writer for {path}")
        self.q = queue.Queue(maxsize=fps * 10)
        self.frames = self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, obs: dict, label: str):
        try:
            self.q.put_nowait(([obs[c] for c in self.cameras], label))
        except Exception:  # noqa: BLE001 - queue.Full
            self.dropped += 1

    def _run(self):
        cv2 = self.cv2
        while (item := self.q.get()) is not None:
            views, label = item
            tiles = []
            for name, img in zip(self.cameras, views):
                tile = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.putText(tile, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(tile)
            frame = np.hstack(tiles)
            cv2.putText(frame, label, (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)
            self.writer.write(frame)
            self.frames += 1

    def close(self):
        self.q.put(None)
        self.thread.join()
        self.writer.release()
        print(f"Video: {self.path} ({self.frames} frames, {self.dropped} dropped)")


def run_robot(args, policy, pre, post, meta, feats, device, task, size):
    robot = make_robot(meta["cameras"], args.port, args.max_relative_target, args.release_torque)
    robot.connect()
    period = 1.0 / args.fps
    rec = None
    step, slow = 0, 0
    completed = False
    try:
        t = time.perf_counter()
        obs = robot.get_observation()
        for c in meta["cameras"]:
            obs[c] = resize_frame(obs[c], size)
        infer(policy, pre, post, obs, feats, device, task)
        policy.reset()
        pre.reset()
        post.reset()
        print(f"Warm-up inference {time.perf_counter() - t:.1f}s")
        print(f"Connected. {'DRY RUN (no actions sent)' if args.dry_run else 'RUNNING'} '{task}' "
              f"for {args.duration}s at {args.fps} fps on {device}. Ctrl+C to stop.", flush=True)
        if args.record:
            path = Path(args.record).expanduser() if args.record != "auto" else (
                Path.home() / "vla-rollouts" / f"{meta.get('run_name') or 'policy'}_{time.strftime('%m%d-%H%M%S')}.mp4")
            rec = VideoRecorder(path, meta["cameras"], size, args.fps)
            print(f"Recording cameras to {path}")
        t_end = time.perf_counter() + args.duration
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            obs = robot.get_observation()
            for c in meta["cameras"]:
                obs[c] = resize_frame(obs[c], size)
                if args.save_frames and step == args.fps:  # after 1 s (auto exposure settled)
                    import cv2
                    Path(args.save_frames).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(Path(args.save_frames) / f"{c}.jpg"), cv2.cvtColor(obs[c], cv2.COLOR_RGB2BGR))
            if rec:
                rec.add(obs, f"t={step / args.fps:5.1f}s  {'DRY RUN' if args.dry_run else 'LIVE'}  {task}")
            action = infer(policy, pre, post, obs, feats, device, task)
            if not args.dry_run:
                robot.send_action(action)
            dt = time.perf_counter() - t0
            slow += dt > period
            if step % args.fps == 0 or args.dry_run and step % 5 == 0:
                state = np.array([obs[f"{j}.pos"] for j in JOINTS])
                act = np.array([action[f"{j}.pos"] for j in JOINTS])
                print(f"t={step / args.fps:5.1f}s state {state.round(1)} -> action {act.round(1)} "
                      f"({dt * 1000:.0f} ms)", flush=True)
            step += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        completed = True
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        try:
            if rec:
                rec.close()
            if args.return_to_start and completed and not args.dry_run:
                from move_to_start import move_to
                print("Returning to the start pose (Ctrl+C aborts)...", flush=True)
                try:
                    move_to(robot)
                except KeyboardInterrupt:
                    print("Return to start aborted.")
        finally:
            robot.disconnect()
        print(f"{step} steps, {slow} over the {period * 1000:.0f} ms budget. "
              f"Torque {'released' if args.release_torque else 'kept on (arm holds pose)'}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="…/checkpoints/<step>/pretrained_model")
    ap.add_argument("--task", help="language instruction (default: first task the model was trained on)")
    ap.add_argument("--device", default="auto", help="auto (xpu > cuda > cpu), xpu, cuda, cpu")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=0, help="control rate (default: dataset fps)")
    ap.add_argument("--n-action-steps", type=int, default=0,
                    help="execute only this many actions of each chunk before re-planning")
    ap.add_argument("--max-relative-target", type=float, default=20.0,
                    help="per-step joint cap in normalized units (0 = off)")
    ap.add_argument("--port", help="follower serial port (default: found by USB serial)")
    ap.add_argument("--dry-run", action="store_true", help="connect and infer, but never send actions")
    ap.add_argument("--record", nargs="?", const="auto", metavar="OUT.mp4",
                    help="record all cameras side by side to one MP4 (no path: ~/vla-rollouts/<run>_<time>.mp4)")
    ap.add_argument("--return-to-start", action="store_true",
                    help="after the run, move slowly to the demos' start pose (skipped on Ctrl+C and in dry runs)")
    ap.add_argument("--save-frames", help="dir: save each camera's resized frame after 1 s (check vs training)")
    ap.add_argument("--release-torque", action="store_true", help="disable torque on exit (arm goes limp)")
    ap.add_argument("--replay", help="prepared dataset dir: open-loop check, no hardware")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    model = args.model.expanduser().resolve()
    try:
        meta = read_meta(model)
    except FileNotFoundError:
        print("WARNING: no vla_meta.json; assuming all cameras, 640x360, no rename")
        meta = {"cameras": list(CAMERAS), "size": list(DEFAULT_SIZE), "rename_map": {}, "tasks": [TASK_PRESENT]}
    size = tuple(meta.get("size") or DEFAULT_SIZE)
    task = args.task or (meta.get("tasks") or [TASK_PRESENT])[0]
    args.fps = args.fps or meta.get("fps") or 30
    device = pick_device(args.device)

    t = time.perf_counter()
    try:
        policy, pre, post = load_policy(model, device, meta.get("rename_map") or {}, args.n_action_steps)
    except ValueError as exc:
        ap.error(str(exc))
    print(f"Loaded {policy.config.type} from {model} on {device} in {time.perf_counter() - t:.1f}s; "
          f"cameras {meta['cameras']} at {size[0]}x{size[1]}; chunk {getattr(policy.config, 'chunk_size', '?')}, "
          f"executing {policy.config.n_action_steps}; task '{task}'")
    print(json.dumps({k: meta.get(k) for k in ("policy", "dataset", "run_name", "steps", "rename_map")}))
    policy.reset()
    feats = ds_features(meta["cameras"], size)
    try:
        if args.replay:
            replay(args, policy, pre, post, meta, feats, device, task, size)
        else:
            run_robot(args, policy, pre, post, meta, feats, device, task, size)
    finally:
        policy.reset()


if __name__ == "__main__":
    main()
