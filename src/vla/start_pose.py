"""Find a new start pose for record_pick.py: the wrist camera looking straight down at the table.

Peter teleoperates with the leader arm; the follower copies it. The wrist camera is shown big with a
crosshair (centre of the image) and the overhead camera small, plus the joint values.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/start_pose.py

Keys (in the "start pose" window):
  space   save this pose (joints + wrist and overhead frames) to runs/start_pose/<MMDD-HHMM>/
  q / Esc quit (follower keeps torque and holds its pose; leader stays free)
Close any Studio session first. Nothing is written to poses.json: pick a saved pose and Claude copies it there.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_pose import LEADER_SERIAL, glide, leader_pose, port_for, send  # noqa: E402
from move_to_start import JOINTS, read_state  # noqa: E402
from run_policy import make_robot  # noqa: E402

FPS = 30


def main():
    from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    out = Path(f"runs/start_pose/{datetime.now():%m%d-%H%M}")
    out.mkdir(parents=True, exist_ok=True)
    robot = make_robot(["overhead", "wrist"], None, max_rel=0, release_torque=False)
    leader = make_teleoperator_from_config(SOLeaderTeleopConfig(
        port=port_for(LEADER_SERIAL, "leader"), id="leader", use_degrees=False))
    robot.connect()
    leader.connect()
    print(f"output {out}", flush=True)
    glide(robot, read_state(robot), leader_pose(leader), 3.0)   # ease onto the leader, no jump

    cv2.namedWindow("start pose", cv2.WINDOW_NORMAL)
    n, note = 0, "move the arm until the wrist camera looks straight down; space = save, q = quit"
    try:
        while True:
            tick = time.perf_counter()
            send(robot, leader_pose(leader))
            obs = robot.get_observation()
            state = np.array([obs[f"{j}.pos"] for j in JOINTS])
            wrist = cv2.cvtColor(obs["wrist"], cv2.COLOR_RGB2BGR)
            over = cv2.cvtColor(obs["overhead"], cv2.COLOR_RGB2BGR)
            h, w = wrist.shape[:2]
            cv2.line(wrist, (w // 2, 0), (w // 2, h), (0, 255, 255), 2)
            cv2.line(wrist, (0, h // 2), (w, h // 2), (0, 255, 255), 2)
            small = cv2.resize(over, (w // 3, h // 3))
            wrist[h - small.shape[0]:, w - small.shape[1]:] = small
            joints = "  ".join(f"{j.split('_')[-1]} {v:.1f}" for j, v in zip(JOINTS, state))
            cv2.putText(wrist, joints, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(wrist, note, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("start pose", wrist)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                n += 1
                cv2.imwrite(str(out / f"pose{n}_wrist.jpg"), cv2.cvtColor(obs["wrist"], cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(out / f"pose{n}_overhead.jpg"), over)
                rec = {"n": n, "time": datetime.now().isoformat(timespec="seconds"),
                       **{j: round(float(v), 1) for j, v in zip(JOINTS, state)}}
                with (out / "poses.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                note = f"saved pose {n}"
                print(f"saved pose {n}: {rec}", flush=True)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
    finally:
        leader.disconnect()
        robot.disconnect()   # torque stays on: the follower holds its pose
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
