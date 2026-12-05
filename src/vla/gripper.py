"""Move only the follower gripper to a value (normalized units), arm joints held where they are. Torque stays on."""
import glob, sys, time
import numpy as np
from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.robots.utils import make_robot_from_config

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
goal_grip = float(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
port = glob.glob("/dev/serial/by-id/*5B8E115559*")[0]
robot = make_robot_from_config(SOFollowerRobotConfig(port=port, id="follower", use_degrees=False,
                                                     disable_torque_on_disconnect=False))
robot.connect()
try:
    obs = robot.get_observation()
    start = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)
    n = max(1, int(seconds * 30))
    for i in range(1, n + 1):
        s = i / n
        s = 3 * s**2 - 2 * s**3
        target = start.copy()
        target[5] = start[5] + (goal_grip - start[5]) * s
        robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, target)})
        time.sleep(1 / 30)
    time.sleep(0.5)
    obs = robot.get_observation()
    final = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)
    print(f"gripper {start[5]:.1f} -> {final[5]:.1f} (goal {goal_grip}); state {final.round(1)}", flush=True)
finally:
    robot.disconnect()
