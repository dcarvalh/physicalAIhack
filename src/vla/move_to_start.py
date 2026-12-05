"""Move the SO-101 follower slowly to the typical start pose of the training demos and hold it there.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/move_to_start.py                        # median start pose of present_v1
  $PY src/vla/move_to_start.py --dataset ~/vla-data/sort_v1 --duration 10

The arm joints move first with smoothstep interpolation while the gripper keeps its current
opening (a held brick is not dropped on the way); then the gripper moves to its start value.
Torque stays on afterwards, so the arm holds the pose. run_policy.py --return-to-start calls move_to().
"""

from __future__ import annotations

import argparse
import glob
import sys
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FOLLOWER_SERIAL = "5B8E115559"
# Median first-frame state of the 25 present_v1 episodes (normalized units, as Studio records).
START_POSE = np.array([-11.4, -29.5, 23.3, 69.8, -3.7, 30.5])


def start_pose_from_dataset(root: str) -> np.ndarray:
    import pandas as pd

    files = glob.glob(f"{root}/data/*/*.parquet")
    if not files:
        sys.exit(f"no data parquet files in {root}")
    d = pd.concat(pd.read_parquet(f) for f in files)
    starts = [np.stack(g.sort_values("index")["observation.state"].values)[0] for _, g in d.groupby("episode_index")]
    return np.median(np.stack(starts), axis=0)


def read_state(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)


def _interp(robot, start: np.ndarray, goal: np.ndarray, seconds: float, fps: int):
    n = max(1, int(seconds * fps))
    for i in range(1, n + 1):
        s = i / n
        s = 3 * s**2 - 2 * s**3  # smoothstep: gentle start and stop
        target = start + (goal - start) * s
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, target)})
        time.sleep(1.0 / fps)


def move_to(robot, target: np.ndarray = START_POSE, duration: float = 8.0, gripper_seconds: float = 1.5,
            fps: int = 30) -> np.ndarray:
    """Move a connected SO follower (normalized units) to `target`; returns the final measured state."""
    start = read_state(robot)
    arm_goal = target.copy()
    arm_goal[5] = start[5]  # keep the grip while the arm moves
    _interp(robot, start, arm_goal, duration, fps)
    _interp(robot, arm_goal, target, gripper_seconds, fps)
    time.sleep(0.5)
    final = read_state(robot)
    print(f"Start pose: from {start.round(1)} -> {final.round(1)} "
          f"(target {target.round(1)}, max error {np.abs(final - target).max():.1f})", flush=True)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="prepared dataset dir: use its median episode start pose instead")
    ap.add_argument("--duration", type=float, default=8.0, help="seconds for the arm move")
    ap.add_argument("--port", help="follower serial port (default: found by USB serial)")
    args = ap.parse_args()

    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.utils import make_robot_from_config

    target = start_pose_from_dataset(args.dataset) if args.dataset else START_POSE
    port = args.port or (glob.glob(f"/dev/serial/by-id/*{FOLLOWER_SERIAL}*") or [None])[0]
    if not port:
        sys.exit("follower arm not found (close any Studio session holding it?)")
    robot = make_robot_from_config(SOFollowerRobotConfig(
        port=port, id="follower", use_degrees=False, disable_torque_on_disconnect=False))
    robot.connect()
    try:
        move_to(robot, target, args.duration)
    finally:
        robot.disconnect()  # torque stays on: the arm holds the pose


if __name__ == "__main__":
    main()
