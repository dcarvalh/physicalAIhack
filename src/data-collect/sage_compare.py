"""Replay an SO-101 SAGE capture in Isaac Lab and score a simulator candidate."""

import argparse
import json
import math
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from asset_paths import ARM_USD
from sage_data import read_positions, run_directory, write_csv, write_json
from so101_joints import JOINT_NAMES

ACTUATOR_FIELDS = {
    "stiffness": "joint_stiffness",
    "damping": "joint_damping",
    "effort_limit_sim": "joint_effort_limits",
    "velocity_limit_sim": "joint_vel_limits",
}


def load_capture(path):
    metadata_bytes = (path / "capture.json").read_bytes()
    meta = json.loads(metadata_bytes)
    if (
        meta.get("format_version") != 1
        or meta.get("position_unit") != "rad"
        or meta.get("timestamp_unit") != "us"
        or meta.get("payload") != "empty_gripper"
    ):
        raise ValueError("Use an unloaded capture from sage_record.py in radians and microseconds.")
    if tuple((path / "joint_list.txt").read_text().splitlines()) != JOINT_NAMES:
        raise ValueError("The capture joint order does not match the workshop arm.")
    control_time, targets, control_hash = read_positions(path / "control.csv")
    state_time, positions, state_hash = read_positions(path / "state_motor.csv")
    if control_time[0] < state_time[0] or control_time[-1] > state_time[-1]:
        raise ValueError("The state samples must span all recorded targets.")
    origin = state_time[0]
    provenance = {
        "capture": str(path.resolve()),
        "sha256": {
            "capture.json": sha256(metadata_bytes).hexdigest(),
            "control.csv": control_hash,
            "state_motor.csv": state_hash,
        },
        "median_state_hz": float(1 / np.median(np.diff(state_time))),
        "max_state_gap_s": float(np.max(np.diff(state_time))),
    }
    return control_time - origin, targets, state_time - origin, positions, provenance


def load_candidate(path):
    candidate = {} if path is None else json.loads(path.read_text())
    if not isinstance(candidate, dict) or set(candidate) - set(JOINT_NAMES):
        raise ValueError("Candidate keys must be SAGE joint names.")
    for name, settings in candidate.items():
        if not isinstance(settings, dict) or set(settings) - ACTUATOR_FIELDS.keys():
            raise ValueError(f"Unknown actuator setting for {name}. Use {', '.join(ACTUATOR_FIELDS)}.")
        for field, value in settings.items():
            minimum = 0 if field in ("stiffness", "damping") else np.finfo(np.float32).tiny
            if type(value) not in (int, float) or not minimum <= value <= np.finfo(np.float32).max:
                raise ValueError(f"Invalid simulator value for {name}.{field}: {value!r}")
    return candidate


def held_targets(times, control_time, targets, initial):
    """Use a recorded command from its timestamp until the next command."""
    indices = np.searchsorted(control_time, times, side="right")
    return np.vstack((initial, targets))[indices]


def simulate(physics_hz, device, candidate, control_time, targets, state_time, positions):
    import torch
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from so101 import SO101_CFG

    cfg = SO101_CFG.copy()
    cfg.prim_path = "/World/Robot"
    for actuator in cfg.actuators.values():
        for key, value in candidate.get(actuator.joint_names_expr[0], {}).items():
            setattr(actuator, key, float(value))
    dt = 1 / physics_hz
    physics = SimulationContext(SimulationCfg(dt=dt, device=device))
    robot = Articulation(cfg)
    physics.reset()
    ids, names = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    if tuple(names) != JOINT_NAMES:
        raise RuntimeError(f"Unexpected simulated joint order: {names}")

    limits = robot.data.joint_pos_limits[0, ids].cpu().numpy()
    outside = (
        (targets.min(axis=0) < limits[:, 0] - 1e-5)
        | (targets.max(axis=0) > limits[:, 1] + 1e-5)
        | (positions[0] < limits[:, 0] - 1e-5)
        | (positions[0] > limits[:, 1] + 1e-5)
    )
    if outside.any():
        bad = ", ".join(name for name, invalid in zip(JOINT_NAMES, outside) if invalid)
        raise ValueError(f"Angles exceed the simulator joint limits for {bad}. Check the joint map.")

    effective = {name: {} for name in JOINT_NAMES}
    for field, attribute in ACTUATOR_FIELDS.items():
        values = getattr(robot.data, attribute)[0, ids].tolist()
        for name, val in zip(JOINT_NAMES, values, strict=True):
            effective[name][field] = val if math.isfinite(val) else None

    q = robot.data.default_joint_pos.clone()
    q[:, ids] = torch.as_tensor(positions[0], dtype=q.dtype, device=device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.reset()

    sim_time = np.arange(math.ceil(state_time[-1] * physics_hz) + 1) / physics_hz
    sim_targets = held_targets(sim_time[:-1], control_time, targets, positions[0])
    commands = torch.as_tensor(sim_targets, dtype=q.dtype, device=device)
    measured = torch.empty((len(sim_time), len(ids)), dtype=q.dtype, device=device)
    measured[0] = q[0, ids]
    with torch.inference_mode():
        for i, command in enumerate(commands, start=1):
            robot.set_joint_position_target(command[None, :], joint_ids=ids)
            robot.write_data_to_sim()
            physics.step(render=False)
            robot.update(dt)
            measured[i] = robot.data.joint_pos[0, ids]
    return sim_time, sim_targets, measured.cpu().numpy(), effective


def compare(state_time, positions, sim_time, sim_positions, score_joints):
    if not np.isfinite(sim_positions).all():
        raise ValueError("Simulation produced nonfinite joint positions.")
    aligned = np.column_stack([
        np.interp(state_time, sim_time, sim_positions[:, i]) for i in range(len(JOINT_NAMES))
    ])
    error = aligned - positions
    rmse = np.sqrt(np.mean(error**2, axis=0))
    peak = np.max(np.abs(error), axis=0)
    per_joint = {
        name: {"rmse_rad": float(r), "peak_abs_error_rad": float(p)}
        for name, r, p in zip(JOINT_NAMES, rmse, peak, strict=True)
    }
    score = float(np.mean([per_joint[name]["rmse_rad"] for name in score_joints]))
    return aligned, error, per_joint, score


def evaluate(args, candidate, capture, output):
    control_time, targets, state_time, positions, provenance = capture
    sim_time, sim_targets, simulated, effective = simulate(
        args.physics_hz, args.device, candidate, control_time, targets, state_time, positions
    )
    score_joints = tuple(dict.fromkeys(args.score_joint or JOINT_NAMES))
    aligned, error, per_joint, score = compare(
        state_time, positions, sim_time, simulated, score_joints
    )
    recorded_target = held_targets(state_time, control_time, targets, positions[0])
    applied_target = held_targets(state_time, sim_time[:-1], sim_targets, positions[0])
    write_csv(
        output / "traces.csv",
        ("time_s", "joint", "real_target_rad", "sim_target_rad", "real_rad", "sim_rad", "error_rad"),
        (
            (t, name, recorded_target[i, j], applied_target[i, j],
             positions[i, j], aligned[i, j], error[i, j])
            for i, t in enumerate(state_time)
            for j, name in enumerate(JOINT_NAMES)
        ),
    )
    with ARM_USD.open("rb") as stream:
        usd_hash = file_digest(stream, "sha256").hexdigest()
    write_json(output / "metrics.json", {
        "format_version": 1,
        "real": provenance,
        "simulation": {
            "physics_hz": args.physics_hz,
            "device": args.device,
            "arm_usd_sha256": usd_hash,
            "actuator_overrides": candidate,
            "effective_actuators": effective,
        },
        "duration_s": float(state_time[-1]),
        "state_samples": len(state_time),
        "score_joints": score_joints,
        "score_rmse_rad": score,
        "per_joint": per_joint,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True, help="Directory from sage_record.py")
    parser.add_argument("--output", type=Path, required=True, help="New candidate result directory")
    parser.add_argument("--actuators", type=Path, help="JSON with per-joint simulator overrides")
    parser.add_argument("--score-joint", choices=JOINT_NAMES, action="append",
                        help="Joint to include in the score. Repeat to select several. Default: all.")
    parser.add_argument("--physics-hz", type=int, default=120, help="Default: workshop physics rate")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 60 <= args.physics_hz <= 1000:
        parser.error("The physics rate must be between 60 and 1000 Hz.")
    if not ARM_USD.is_file():
        parser.error(f"The workshop robot asset is missing: {ARM_USD}")
    try:
        candidate = load_candidate(args.actuators)
        capture = load_capture(args.real)
        with run_directory(args.output) as output:
            from isaaclab.app import AppLauncher

            app = AppLauncher(headless=True, device=args.device, fast_shutdown=False).app
            try:
                evaluate(args, candidate, capture, output)
            finally:
                app.close(wait_for_replicator=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
