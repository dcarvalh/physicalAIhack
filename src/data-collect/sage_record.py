"""Record an unloaded SO-101 teleop trial for SAGE, without cameras."""

import argparse
import json
import re
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sage_data import run_directory, write_csv, write_json, write_sage_logs
from so101_joints import JOINT_NAMES, JOINTS, LIMITS
from teleop import connect_calibrated, joint_vector, make_arm, terminal_keys

TARGET_LIMIT = 5.0
# Current-to-torque proxy from the SAGE SO-101 collector for 12 V STS3215 servos.
TORQUE_PER_CURRENT_COUNT = 0.022814


def angles(values, endpoints):
    fraction = (values + [100, 100, 100, 100, 100, 0]) / [200, 200, 200, 200, 200, 100]
    return endpoints[:, 0] + fraction * (endpoints[:, 1] - endpoints[:, 0])


def joint_map(path):
    if path is None:
        return LIMITS
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != set(JOINT_NAMES):
        raise ValueError("The joint map needs a pair of endpoint angles for every SAGE joint.")
    ranges = np.asarray([data[name] for name in JOINT_NAMES], dtype=float)
    if ranges.shape != LIMITS.shape or not np.isfinite(ranges).all():
        raise ValueError("Each joint map entry needs two finite angles in radians.")
    if (ranges[:, 0] == ranges[:, 1]).any():
        raise ValueError("Each joint needs two distinct endpoints.")
    return ranges


def capture(leader, follower, poll, hz, duration, clock=time.monotonic, wait=time.sleep):
    state_time, state, currents = [], [], []
    command_time, commands = [], []
    print("Match the arms at rest, then press s. Press f to save or x to discard.", flush=True)
    while (key := poll()) != "s":
        if key == "x":
            return None
        wait(0.02)

    start = clock()
    while True:
        tick = clock()
        key = poll()
        if key == "x":
            return None
        finish = key == "f" or tick - start >= duration
        state.append(joint_vector(follower.get_observation()))
        state_time.append(clock())
        raw = follower.bus.sync_read("Present_Current", normalize=False)
        currents.append([raw[name.removesuffix(".pos")] for name in JOINTS])
        if finish:
            break
        action = joint_vector(leader.get_action())
        if not commands and np.max(abs(action - state[-1])) > TARGET_LIMIT:
            raise ValueError("The leader and follower are too far apart at the start.")
        sent = follower.send_action(dict(zip(JOINTS, map(float, action), strict=True)))
        command_time.append(clock())
        commands.append(joint_vector(sent))
        wait(max(0.0, tick + 1.0 / hz - clock()))
    if len(commands) < 2:
        raise ValueError("The recording ended before two targets were sent.")
    return command_time, commands, state_time, state, currents


def save_capture(path, samples, endpoints, metadata):
    command_time, commands, state_time, state, currents = map(np.asarray, samples)
    first = state_time[0]
    command_time, state_time = command_time - first, state_time - first
    positions = angles(state, endpoints)
    velocity = np.gradient(positions, state_time, axis=0)
    torque = currents * TORQUE_PER_CURRENT_COUNT * np.sign(endpoints[:, 1] - endpoints[:, 0])
    write_sage_logs(
        path, command_time * 1e6, angles(commands, endpoints),
        state_time * 1e6, positions, velocity, torque,
    )
    write_csv(path / "event.csv", ("type", "timestamp", "event"), [
        ("EVENT", 0, "CONTROL_MODE_ENABLE"),
        ("EVENT", 0, "MOTION_START"),
        ("EVENT", state_time[-1] * 1e6, "DISABLE"),
    ])
    write_json(path / "capture.json", {
        **metadata,
        "format_version": 1,
        "payload": "empty_gripper",
        "position_unit": "rad",
        "timestamp_unit": "us",
        "timestamps": "host monotonic, at the end of each position read or target write",
        "velocity": "finite differences of measured positions",
        "torque": "uncalibrated motor-current estimate",
        "joint_map_rad": dict(zip(JOINT_NAMES, endpoints.tolist(), strict=True)),
        "state_samples": len(state),
        "command_samples": len(commands),
        "duration_s": float(state_time[-1]),
        "median_state_hz": float(1 / np.median(np.diff(state_time))),
        "max_state_gap_s": float(np.max(np.diff(state_time))),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("leader", "follower"):
        parser.add_argument(f"--{arm}-port", required=True)
        parser.add_argument(f"--{arm}-id", required=True, help="Saved LeRobot calibration ID")
    parser.add_argument("--output", type=Path, required=True, help="SAGE capture root")
    parser.add_argument("--run", required=True, help="Unique name for this recording")
    parser.add_argument("--hz", type=int, default=50, help="Requested collection rate")
    parser.add_argument("--duration", type=float, default=30, help="Maximum recording seconds")
    parser.add_argument("--joint-map", type=Path, help="JSON with calibrated endpoint angles")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Use letters, digits, underscores or hyphens in the run name.")
    if not 1 <= args.hz <= 50 or not 1 <= args.duration <= 120:
        parser.error("Use 1–50 Hz and a duration of 1–120 seconds.")
    if Path(args.leader_port).resolve() == Path(args.follower_port).resolve():
        parser.error("Use a different serial port for each arm.")
    if not sys.stdin.isatty():
        parser.error("An on-site operator must run this from an interactive terminal.")
    try:
        endpoints = joint_map(args.joint_map)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    destination = args.output / "real" / "so101" / "custom" / args.run
    if destination.exists():
        parser.error(f"Choose a new run directory: {destination}")
    print("Connecting can energize the follower. The adult station operator must have "
          "both arms secured and the follower power switch within reach.")
    if input("Adult station operator: type CONNECT when ready: ").strip() != "CONNECT":
        return
    with ExitStack() as stack:
        poll = stack.enter_context(terminal_keys())
        leader = connect_calibrated(stack, make_arm("leader", args.leader_port, args.leader_id))
        follower = connect_calibrated(stack, make_arm(
            "follower", args.follower_port, args.follower_id, max_relative_target=TARGET_LIMIT
        ))
        samples = capture(leader, follower, poll, args.hz, args.duration)
        pid = {
            term: getattr(follower.config, f"position_{term}_coefficient", None)
            for term in ("p", "i", "d")
        }
    if samples is None:
        print("Capture discarded.")
        return
    with run_directory(destination) as staging:
        save_capture(staging, samples, endpoints, {
            "leader_id": args.leader_id,
            "follower_id": args.follower_id,
            "requested_hz": args.hz,
            "lerobot_version": version("lerobot"),
            "follower_pid_config": pid,
            "max_relative_target": TARGET_LIMIT,
            "joint_map_source": args.joint_map.name if args.joint_map else "workshop_nominal",
        })
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
