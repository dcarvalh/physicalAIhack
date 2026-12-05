"""Record an unloaded SO-101 teleop trial for SAGE, without cameras."""

import argparse
import json
import re
import sys
import time
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sage_data import run_directory, write_csv, write_json, write_sage_logs
from so101_joints import JOINT_NAMES, JOINTS, LIMITS
from teleop import connect_calibrated, joint_vector, make_arm, terminal_keys

TARGET_LIMIT = 5.0
# Keep these USB serials in sync with calibrations/stable/README.md.
STABLE_SERIALS = {"leader": "5C93149332", "follower": "5B8E115559"}
STABLE_CALIBRATIONS = Path(__file__).resolve().parents[2] / "calibrations" / "stable"
# Current-to-torque proxy from the SAGE SO-101 collector for 12 V STS3215 servos.
TORQUE_PER_CURRENT_COUNT = 0.022814


def stable_ports(by_id=Path("/dev/serial/by-id")):
    ports = {}
    for role, serial in STABLE_SERIALS.items():
        token = re.compile(rf"(?<![A-Za-z0-9]){serial}(?![A-Za-z0-9])")
        matches = [path for path in by_id.glob("usb-*") if token.search(path.name) and path.exists()]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one connected {role} with USB serial {serial} under {by_id}, "
                f"found {len(matches)}."
            )
        # Keep the by-id path when opening the arm. ttyACM numbers can change.
        ports[role] = str(matches[0])
    return ports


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
    parser.add_argument("--stable-station", action="store_true",
                        help="Use the two USB serials and files documented in calibrations/stable.")
    for arm in STABLE_SERIALS:
        parser.add_argument(f"--{arm}-port", help="Serial port for a custom station")
        parser.add_argument(f"--{arm}-id", help="Saved LeRobot calibration ID for a custom station")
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
    ports = {role: getattr(args, f"{role}_port") for role in STABLE_SERIALS}
    ids = {role: getattr(args, f"{role}_id") for role in STABLE_SERIALS}
    if args.stable_station and any((*ports.values(), *ids.values())):
        parser.error("Use --stable-station by itself for arm selection or supply all four port and ID options.")
    if not args.stable_station and not all((*ports.values(), *ids.values())):
        parser.error("Use --stable-station or supply a port and calibration ID for each arm.")
    calibration_files = {}
    try:
        if args.stable_station:
            ports = stable_ports()
            ids = {role: role for role in STABLE_SERIALS}
            calibration_files = {
                role: (STABLE_CALIBRATIONS / f"so101_{role}.json").read_bytes()
                for role in STABLE_SERIALS
            }
        endpoints = joint_map(args.joint_map)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if Path(ports["leader"]).resolve() == Path(ports["follower"]).resolve():
        parser.error("Use a different serial port for each arm.")
    if not sys.stdin.isatty():
        parser.error("An on-site operator must run this from an interactive terminal.")
    destination = args.output / "real" / "so101" / "custom" / args.run
    if destination.exists():
        parser.error(f"Choose a new run directory: {destination}")
    for role, port in ports.items():
        print(f"{role.title()} {ids[role]} on {port}")
    print("Connecting can energize the follower. The adult station operator must have "
          "both arms secured and the follower power switch within reach.")
    if input("Adult station operator: type CONNECT when ready: ").strip() != "CONNECT":
        return
    with ExitStack() as stack:
        poll = stack.enter_context(terminal_keys())
        settings = {role: {} for role in STABLE_SERIALS}
        if calibration_files:
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="so101-calibration-")))
            for role, contents in calibration_files.items():
                (directory / f"{ids[role]}.json").write_bytes(contents)
                settings[role]["calibration_dir"] = directory
        settings["follower"]["max_relative_target"] = TARGET_LIMIT
        leader, follower = (
            connect_calibrated(stack, make_arm(role, ports[role], ids[role], **settings[role]))
            for role in STABLE_SERIALS
        )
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
            "leader_id": ids["leader"],
            "follower_id": ids["follower"],
            "stable_station": {
                role: {"usb_serial": STABLE_SERIALS[role], "calibration_sha256": sha256(data).hexdigest()}
                for role, data in calibration_files.items()
            } if calibration_files else None,
            "requested_hz": args.hz,
            "lerobot_version": version("lerobot"),
            "follower_pid_config": pid,
            "max_relative_target": TARGET_LIMIT,
            "joint_map_source": args.joint_map.name if args.joint_map else "workshop_nominal",
        })
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
