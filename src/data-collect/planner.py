"""Plan vertical grasps for settled bricks for the workshop SO-101 USD on a level table.

Positions are bounding-box centers in metres, relative to the environment.
The base link has the authored +90 degree Z rotation and zero translation.
Joint targets and yaw are in radians. A positive jaw angle opens the jaw.
"""

from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np
from scipy.spatial.transform import Rotation
from so101_joints import JOINT_NAMES, LIMITS

PRESENTATION_TOLERANCE_M = 0.016
DISTRACTOR_TOLERANCE_M = 0.012
OPEN = 0.50
HOME = np.array([0.0, -0.15, 0.15, 0.50, 0.0, OPEN])

# Joint offsets in the world axes at the authored zero pose, in metres.
BASE = np.array([0.0230745, 0.0207909, 0.0948817])
SHOULDER = np.array([0.0303992, -0.0182778, 0.0542000])
UPPER_ARM = np.array([0.0280000, 0.0, 0.1125700])
FOREARM = np.array([0.1349000, 0.0, 0.0052000])
WRIST = np.array([0.0611000, 0.0181000, 0.0])
GRIPPER_AXES = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])


def gripper_pose(q):
    """Return the gripper link origin and its local axes in the environment."""
    pan, pitch, elbow, wrist, roll = q[:5]
    rz = Rotation.from_euler("z", -pan)
    ry = Rotation.from_euler("y", [[pitch], [pitch + elbow], [pitch + elbow + wrist]])
    offsets = ry.apply([UPPER_ARM, FOREARM, WRIST])
    origin = BASE + rz.apply(SHOULDER + offsets.sum(axis=0))
    axes = (
        (rz * ry[2]).as_matrix()
        @ GRIPPER_AXES
        @ Rotation.from_euler("z", roll).as_matrix()
    )
    return origin, axes


def _vertical_target(center, yaw, width, jaw):
    """Solve the two-link arm in its pitch plane with the fingers pointing down."""
    # The inner face of the fixed finger is 7.9 mm from the gripper axis.
    # Place the box center 7.4 mm above the finger tip at Z = -104.4 mm.
    finger_offset = width / 2 - 0.0079
    x = center[0] - finger_offset * cos(yaw) - BASE[0]
    y = center[1] - finger_offset * sin(yaw) - BASE[1]
    lateral = SHOULDER[1] + WRIST[1]
    radius = hypot(x, y)
    if radius <= abs(lateral):
        raise ValueError("Point is too close to the base axis.")
    pan = asin(lateral / radius) - atan2(y, x)
    reach = (radius**2 - lateral**2) ** 0.5 - SHOULDER[0]
    height = center[2] + 0.097 + WRIST[0] - BASE[2] - SHOULDER[2]
    roll = (yaw + pan + pi) % (2 * pi) - pi
    return _joint_target(pan, reach, height, pi / 2, roll, jaw)


def _joint_target(pan, reach, height, wrist_pitch, roll, jaw):
    first = hypot(UPPER_ARM[0], UPPER_ARM[2])
    second = hypot(FOREARM[0], FOREARM[2])
    cosine = (reach**2 + height**2 - first**2 - second**2) / (2 * first * second)
    if abs(cosine) > 1:
        raise ValueError("Point exceeds the reach of the arm.")
    bend = -acos(cosine)
    upper_angle = atan2(UPPER_ARM[2], UPPER_ARM[0])
    pitch = (
        upper_angle
        + atan2(second * sin(bend), first + second * cos(bend))
        - atan2(height, reach)
    )
    elbow = atan2(FOREARM[2], FOREARM[0]) - upper_angle - bend
    q = np.array([pan, pitch, elbow, wrist_pitch - pitch - elbow, roll, jaw])
    if np.any(q < LIMITS[:, 0]) or np.any(q > LIMITS[:, 1]):
        raise ValueError("A joint target exceeds the USD limits.")
    return q


def _inspection_target(center, yaw, width, jaw, roll):
    """Tilt the held brick forward when an upright grasp cannot reach."""
    try:
        return _vertical_target(center, yaw, width, jaw)
    except ValueError:
        pass

    x, y, z = center - BASE
    radius = hypot(x, y)
    finger_offset = width / 2 - 0.0079
    lateral = SHOULDER[1] + WRIST[1] + finger_offset * sin(roll)
    if radius <= abs(lateral):
        raise ValueError("Inspection point is too close to the base axis.")
    pan = asin(lateral / radius) - atan2(y, x)
    for pitch in np.deg2rad([75, 60, 45, 30, 15]):
        # Add the distance from the wrist pivot to the held brick center.
        extension = (WRIST[0] + 0.097) * cos(pitch)
        extension += finger_offset * sin(pitch) * cos(roll)
        height = z - SHOULDER[2] + (WRIST[0] + 0.097) * sin(pitch)
        height -= finger_offset * cos(pitch) * cos(roll)
        reach = (radius**2 - lateral**2) ** 0.5 - SHOULDER[0] - extension
        try:
            return _joint_target(pan, reach, height, pitch, roll, jaw)
        except ValueError:
            continue
    raise ValueError("Inspection point exceeds the reach of the arm.")


def grasp_geometry(quat_wxyz, local_size):
    """Return horizontal grasp axis, footprint dimensions, and vertical extent."""
    axes = Rotation.from_quat(np.roll(quat_wxyz, -1)).as_matrix()
    vertical = np.argmax(np.abs(axes[2]))
    if abs(axes[2, vertical]) < np.cos(np.deg2rad(15)):
        raise ValueError("The settled brick is too tilted for a vertical grasp.")
    horizontal = [axis for axis in range(3) if axis != vertical]
    narrow, wide = sorted(horizontal, key=lambda axis: local_size[axis])
    yaw = atan2(axes[1, narrow], axes[0, narrow])
    height = np.abs(axes[2]) @ local_size
    return yaw, [local_size[narrow], local_size[wide], height]


def plan(
    brick_center, brick_yaw, brick_size, inspection_xyz, drop_xyz, start_q, *, fps=15, task="pick-place"
):
    """Return (stage, q) frames for a pick or a complete transfer.

    End the pick stage at the inspection pose with the jaw closed. End the
    place stage above the drop point with the jaw open. Use the same fps in
    all environments to synchronize the stages. Set the arm to start_q first.
    """
    if task not in ("pick", "pick-place"):
        raise ValueError("Select pick or pick-place.")
    pick, inspect, size, start = [
        np.asarray(v, dtype=float)
        for v in (brick_center, inspection_xyz, brick_size, start_q)
    ]
    points = [pick, inspect, size]
    if task == "pick-place":
        drop = np.asarray(drop_xyz, dtype=float)
        points.append(drop)
    if any(v.shape != (3,) for v in points) or start.shape != (6,):
        raise ValueError(
            "Use three coordinates for each point and size, and six joint angles."
        )
    if not np.all(np.isfinite(np.concatenate([*points, start, [brick_yaw, fps]]))):
        raise ValueError("Coordinates, angles, and frame rate must be finite.")
    if (
        fps <= 0
        or np.any(size <= 0)
        or np.any(start < LIMITS[:, 0])
        or np.any(start > LIMITS[:, 1])
    ):
        raise ValueError("Check the frame rate, brick size, and starting joint limits.")
    width = min(size[:2])
    if not 0.015 <= width <= 0.032:
        raise ValueError("The gripper supports brick widths from 15 to 32 mm.")
    # The moving finger travels about 75 mm per radian near contact.
    close = (width - 0.0158) / 0.075 - 0.065
    # Use about 22 mm of clearance across the open fingers at pickup.
    approach_jaw = min(OPEN, (width - 0.0158 + 0.022) / 0.075)
    lift = np.array([0.0, 0.0, 0.055])
    waypoints = [
        ("pick", pick + lift, approach_jaw, 1.10),
        ("pick", pick, approach_jaw, 0.65),
        ("pick", pick, close, 0.45),
        ("pick", pick, close, 0.30),
        ("pick", pick + lift, close, 0.65),
        ("pick", inspect, close, 0.80),
        ("pick", inspect, close, 0.45),
    ]
    if task == "pick-place":
        # At the outer plate, move toward the base to gain height. Use a short
        # vertical section next to the brick for the last approach and release.
        outer_hover = drop + lift
        outer_hover[:2] += 0.15 * (BASE[:2] - drop[:2])
        near_drop = drop + [0.0, 0.0, 0.015]
        waypoints.extend([
            ("place", outer_hover, close, 1.10),
            ("place", near_drop, close, 0.55),
            ("place", drop, close, 0.40),
            ("place", drop, close, 0.25),
            ("place", drop, OPEN, 0.45),
            ("place", near_drop, OPEN, 0.40),
            ("place", outer_hover, OPEN, 0.55),
            ("place", outer_hover, OPEN, 0.40),
        ])
    # A rectangle permits two equivalent grips. A square permits four.
    yaw = brick_yaw + (pi / 2 if size[1] < size[0] else 0)
    angles = [yaw, yaw + pi]
    if abs(size[0] - size[1]) < 0.0001:
        angles.extend([yaw + pi / 2, yaw - pi / 2])
    options = []
    for angle in angles:
        try:
            grasp_roll = _vertical_target(pick, angle, width, close)[4]
            targets = [
                _inspection_target(point, angle, width, jaw, grasp_roll)
                if point is inspect
                else _vertical_target(point, angle, width, jaw)
                for _, point, jaw, _ in waypoints
            ]
        except ValueError:
            continue
        travel = np.diff(np.vstack([start, *targets]), axis=0)
        # Avoid wrist wraps in flight and favor a short approach from home.
        cost = np.sum(np.linalg.norm(travel, axis=1))
        if np.max(np.abs(travel[:, 4])) < pi:
            options.append((cost, targets))
    if not options:
        raise ValueError(
            f"No grasp can reach all {task} waypoints from pick {pick} through inspection {inspect}."
        )
    _, targets = min(options, key=lambda pair: pair[0])
    frames = []
    for (stage, _, _, duration), target in zip(waypoints, targets):
        count = max(1, round(duration * fps))
        for fraction in np.arange(1, count + 1) / count:
            alpha = fraction**2 * (3 - 2 * fraction)
            frames.append((stage, start + alpha * (target - start)))
        start = target
    return frames


def vary_motion(frames, seed, fps):
    """Add smooth joint offsets during motion. Keep the jaw and holds exact."""
    rng = np.random.default_rng([seed, 81])
    amplitude = np.deg2rad(rng.uniform(0.1, 0.6, 5))
    frequency = rng.uniform(0.4, 1.1, 5)
    phase = rng.uniform(0, 2 * np.pi, 5)
    nominal = np.stack([q[:5] for _, q in frames])
    speed = np.linalg.norm(np.gradient(nominal, axis=0), axis=1) * fps
    for i, (stage, q) in enumerate(frames):
        offset = amplitude * np.sin(2 * np.pi * frequency * i / fps + phase)
        varied = q.copy()
        varied[:5] = np.clip(q[:5] + min(1.0, speed[i]) * offset, *LIMITS[:5].T)
        frames[i] = (stage, varied)
    return {"amplitude_rad": amplitude.tolist(), "frequency_hz": frequency.tolist(),
            "phase_rad": phase.tolist()}
