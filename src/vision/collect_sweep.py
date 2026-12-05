"""Collect PatchCore photos: the arm holds a brick at the saved inspection pose and turns the wrist.

The follower moves to the `inspect` pose in src/vla/poses.json with the gripper open. You put a brick in the
gripper and press Enter. It closes, turns wrist_roll through --views angles across `inspect_roll_sweep`, saves one
full 1280x720 frame per angle to data/raw/<label>/, turns the wrist back and opens again. Then the next brick.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  PYTHONPATH=src $PY -m vision.collect_sweep --label good
  PYTHONPATH=src $PY -m vision.collect_sweep --label marked
  PYTHONPATH=src $PY -m vision.collect_sweep --label empty         # no brick: the gripper closes empty
  PYTHONPATH=src python3 -m vision.collect_sweep --dry-run         # no hardware: print the plan only

The photos match the ones the sorting cycle takes (~/vla-recordings/pick_inspect, from src/vla/record_pick.py):
the camera is locked to fixed values measured to give the same colours (PICK_LOCK), and the arm's
gravity sag at the inspect pose is cancelled the same way record_pick.inspect() does it.

Good photos: every brick colour, and re-grip each brick in its 4 directions (the 2 faces against the fingers
never show). Close any Studio session first: it holds the arm port and the cameras.
Next: python -m vision.prepare (it uses data/raw/crop_box.json, written here from poses.json), then
vision.train_patchcore and vision.calibrate (see src/vision/README.md).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FOLLOWER_SERIAL = "5B8E115559"     # same as src/vla/inspect_pose.py
INSPECT_SERIAL = "243722061698"    # inspection (side) D415
POSES = vconfig.path("src/vla/poses.json")
ROLL_DEG_PER_UNIT = (3977 - 130) / 200 * 360 / 4096   # follower calibration, as in inspect_pose.py
ROLL = JOINTS.index("wrist_roll")
GRIP = JOINTS.index("gripper")
SAG_MAX = 8.0   # max per-joint over-command to cancel gravity sag at the inspect pose (as record_pick.py)
# Fixed values that reproduce the pick recorder's inspection photos (~/vla-recordings/pick_inspect, 53 eps, wall
# BGR 149/148/146 +-2). Those were taken on librealsense AUTO (opening the camera resets lock_cameras.sh's V4L2
# values). Measured 5 Dec ~17:15 by sweeping white balance x gain: 3800 K / gain 48 gives wall 151/145/147, closer
# than auto now. Exposure in 100 us units: 200 = 20 ms = two 50 Hz mains cycles, no flicker.
PICK_LOCK = {"exposure": 200.0, "gain": 48.0, "white_balance": 3800.0}


def load_poses(path: Path) -> tuple[np.ndarray, tuple[float, float], list[int]]:
    p = json.loads(path.read_text())
    inspect = np.array([p["inspect"][j] for j in JOINTS], dtype=float)
    lo, hi = p.get("inspect_roll_sweep", [-98.0, 98.0])
    return inspect, (float(lo), float(hi)), [int(v) for v in p["inspection_crop_xywh_1280x720"]]


def port_for(serial: str) -> str:
    hits = glob.glob(f"/dev/serial/by-id/*{serial}*")
    if not hits:
        sys.exit(f"follower arm ({serial}) not found: is a Studio session holding it?")
    return hits[0]


def read_state(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)


def glide(robot, a: np.ndarray, b: np.ndarray, speed: float, min_s: float = 0.6, fps: int = 30) -> np.ndarray:
    """Smoothstep from a to b, no joint faster than `speed` normalized units per second on average."""
    seconds = max(min_s, float(np.abs(b - a).max()) / speed)
    n = max(1, int(seconds * fps))
    for i in range(1, n + 1):
        s = i / n
        pose = a + (b - a) * (3 * s**2 - 2 * s**3)
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, pose)})
        time.sleep(1 / fps)
    return b.copy()


def sag_fixed(robot, target: np.ndarray, pose: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Gravity holds the arm below `target` (elbow ~5 units with a brick). Command past it by the measured error,
    once, as record_pick.inspect() does. Returns (pose last commanded, the corrected pose to come back to)."""
    time.sleep(0.3)
    sag = np.clip(target - read_state(robot), -SAG_MAX, SAG_MAX)
    sag[ROLL] = sag[GRIP] = 0.0
    cmd = target + sag
    if np.abs(sag).max() > 1.5:
        pose = glide(robot, pose, cmd, speed)
        time.sleep(0.3)
    err = np.abs(read_state(robot) - target)
    err[ROLL] = err[GRIP] = 0.0
    print(f"  pose error after sag fix {err.max():.1f} ({JOINTS[int(err.argmax())]})", flush=True)
    return pose, cmd


def check_crop_box(raw: Path, box: list[int]) -> None:
    """vision.prepare reads data/raw/crop_box.json first. All photos in data/raw must share one box."""
    f = raw / "crop_box.json"
    if f.exists():
        old = json.loads(f.read_text()).get("box")
        if old != box:
            sys.exit(f"{f} has box {old}, poses.json has {box}. Photos with different boxes or sizes must not be "
                     f"mixed: move the old data/raw away, or use --raw with a new folder.")
        return
    raw.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"box": box}))
    print(f"crop box {box} -> {f} (vision.prepare uses it)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="good", choices=["good", "marked", "empty"])
    ap.add_argument("--views", type=int, default=12, help="wrist angles per brick, spread over inspect_roll_sweep")
    ap.add_argument("--open", type=float, default=40.0, help="gripper value to hand the brick in and out")
    ap.add_argument("--settle", type=float, default=0.4, help="seconds to wait still before each photo")
    ap.add_argument("--speed", type=float, default=40.0, help="max joint speed, normalized units per second")
    ap.add_argument("--raw", type=Path, default=vconfig.path("data/raw"))
    ap.add_argument("--poses", type=Path, default=POSES)
    ap.add_argument("--lock", action="store_true",
                    help="auto-settle, lock exposure/white balance at the auto values and save them to --lock-file. "
                         "Default: apply --lock-file if it exists, else PICK_LOCK (matches the pick recorder's photos)")
    ap.add_argument("--lock-file", type=Path, default=None, help="camera lock JSON (default data/camera_lock.json)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, no robot or camera")
    a = ap.parse_args()

    inspect, (lo, hi), box = load_poses(a.poses)
    rolls = np.linspace(lo, hi, a.views)
    out = a.raw / a.label
    print(f"inspect pose: {dict(zip(JOINTS, inspect.round(1).tolist()))}")
    print(f"{a.views} wrist angles: {rolls.round(1).tolist()} "
          f"(~{(hi - lo) * ROLL_DEG_PER_UNIT:.0f} deg in total); photos -> {out}")
    if a.dry_run:
        print(f"crop box {box}; gripper closes to {inspect[GRIP]}, opens to {a.open}. Dry run: nothing moved.")
        return

    check_crop_box(a.raw, box)
    out.mkdir(parents=True, exist_ok=True)

    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.utils import make_robot_from_config

    from .collect import LOCK_FILE, apply_lock, grab, lock_camera, open_realsense

    pipe, sensor, _ = open_realsense(INSPECT_SERIAL, 1280, 720, 30)
    for _ in range(30):   # let auto exposure settle before locking
        grab(pipe)
    lock_file = a.lock_file or vconfig.path(LOCK_FILE)
    if a.lock:
        vals = lock_camera(pipe, sensor)
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(json.dumps(vals, indent=2))
        print("camera locked:", vals, "->", lock_file)
    elif lock_file.exists():
        apply_lock(sensor, json.loads(lock_file.read_text()))
        print("camera lock applied from", lock_file)
    else:
        apply_lock(sensor, PICK_LOCK)
        print("camera locked to match the pick recorder's photos:", PICK_LOCK)
    try:
        import pyrealsense2 as rs
        sensor.set_option(rs.option.power_line_frequency, 1)   # 50 Hz, as lock_cameras.sh
    except Exception as e:  # noqa: BLE001
        print("could not set power line frequency:", e)
    for _ in range(10):   # let the new settings take effect
        grab(pipe)

    robot = make_robot_from_config(SOFollowerRobotConfig(
        port=port_for(FOLLOWER_SERIAL), id="follower", use_degrees=False, disable_torque_on_disconnect=False))
    robot.connect()
    log = (a.raw / "collect_sweep.jsonl").open("a")
    hold, open_ = inspect.copy(), inspect.copy()
    open_[GRIP] = a.open
    n_brick = n_photo = 0
    try:
        pose = glide(robot, read_state(robot), open_, a.speed, min_s=3.0)
        while True:
            what = "keep the gripper empty" if a.label == "empty" else f"put a {a.label} brick in the gripper"
            if input(f"\n[{a.label}] {what}, then Enter (q = quit): ").strip().lower() == "q":
                break
            n_brick += 1
            pose = glide(robot, pose, hold, a.speed, min_s=1.0)
            time.sleep(0.2)
            pose, held = sag_fixed(robot, hold, pose, a.speed)
            stamp = datetime.now().strftime("%m%d-%H%M%S")
            for k, r in enumerate(rolls):
                nxt = pose.copy()
                nxt[ROLL] = r
                pose = glide(robot, pose, nxt, a.speed)
                time.sleep(a.settle)
                for _ in range(3):   # drop buffered frames
                    rgb = grab(pipe)
                st = read_state(robot)
                name = f"{stamp}_v{k:02d}_roll{st[ROLL]:+05.0f}.png"
                cv2.imwrite(str(out / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                log.write(json.dumps({"file": f"{a.label}/{name}", "brick": n_brick,
                                      "joints": dict(zip(JOINTS, st.round(1).tolist()))}) + "\n")
                n_photo += 1
            log.flush()
            pose = glide(robot, pose, held, a.speed)   # wrist back to the inspect roll
            pose = glide(robot, pose, open_, a.speed, min_s=1.0)
            print(f"brick {n_brick}: {len(rolls)} photos saved ({n_photo} this session). Take the brick out.")
    finally:
        log.close()
        pipe.stop()
        robot.disconnect()   # torque stays on: the follower holds its pose
        print(f"done: {n_photo} photos in {out}")


if __name__ == "__main__":
    main()
