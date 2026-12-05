"""Settle the follower onto the place start pose: via an overshoot of shoulder_lift, gripper held at 17.2.
`settle_place_start.py pick`: the pick start pose instead (median first state of the 53 pick_2cam demos), gripper open 29.0.
Exit code 0 only if every arm joint ends within TOL of the target."""
import glob, sys, time
import numpy as np
from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.utils import make_robot_from_config

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
PICK = len(sys.argv) > 1 and sys.argv[1] == "pick"
TARGET = np.array([-5.4, -31.2, 11.9, 81.7, -53.9, 29.0] if PICK else [-23.6, -8.3, -3.7, 66.1, -53.0, 17.2])
TOL = 1.5
port = glob.glob("/dev/serial/by-id/*5B8E115559*")[0]   # follower, by serial
robot = make_robot_from_config(SOFollowerRobotConfig(port=port, id="follower", use_degrees=False,
                                                     disable_torque_on_disconnect=False))


def state():
    o = robot.get_observation()
    return np.array([o[f"{j}.pos"] for j in JOINTS], dtype=float)


def glide(a, b, sec):
    n = int(sec * 30)
    for i in range(1, n + 1):
        s = i / n
        s = 3 * s**2 - 2 * s**3
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, a + (b - a) * s)})
        time.sleep(1 / 30)


robot.connect()
try:
    final = None
    for attempt in range(3):
        cur = state()
        if attempt == 0:
            grip = 29.0 if PICK else (17.2 if cur[5] < 30 else 50.0)      # open gripper = no brick: keep it open
            TARGET[5] = grip
            print(f"start {cur.round(1)}; gripper -> {grip}", flush=True)
        cur_cmd = cur.copy(); cur_cmd[5] = TARGET[5]
        via = TARGET.copy(); via[1] = TARGET[1] - 6 - 3 * attempt; via[2] = TARGET[2] - 6 - 3 * attempt  # approach lift+elbow from below
        glide(cur_cmd, via, max(2.0, np.abs(via - cur)[:5].max() / 12))   # <= ~12 units/s
        time.sleep(0.3)
        glide(via, TARGET, 1.5)
        time.sleep(0.8)
        final = state()
        err = np.abs(final - TARGET)[:5]
        print(f"attempt {attempt}: {final.round(1)}  max arm error {err.max():.1f}", flush=True)
        if err.max() <= TOL:
            break
    sys.exit(0 if np.abs(final - TARGET)[:5].max() <= TOL else 3)
finally:
    robot.disconnect()
