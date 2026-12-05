"""Joint order and nominal workshop ranges shared by recording and simulation."""

import numpy as np

JOINT_NAMES = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
LIMITS = np.deg2rad(
    [[-110, 110], [-100, 100], [-100, 90], [-95, 95], [-160, 160], [-10, 100]]
)

LOW, HIGH = LIMITS.T


def normalized(q):
    u = np.clip((q - LOW) / (HIGH - LOW), 0, 1)
    return (u * [200, 200, 200, 200, 200, 100] - [100, 100, 100, 100, 100, 0]).astype(
        "float32"
    )
