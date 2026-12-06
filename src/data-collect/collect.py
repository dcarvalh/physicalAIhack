"""Collect simulated pick or pick-and-place demonstrations."""

import argparse
from pathlib import Path

import numpy as np
from actuator_profile import DEFAULT_PROFILE, load_profile
from camera_calibration import CLASSIC_NAMES, load_camera_calibration
from scipy.spatial.transform import Rotation


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["planner", "sim-teleop"])
    p.add_argument("--task", choices=["pick", "pick-place"], default="pick",
                   help="Stop at presentation (pick), or continue to the plate (pick-place).")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", choices=["local", "cloud"], default="local")
    p.add_argument("--envs", type=int)
    p.add_argument("--episodes", "--count", type=int, help="Number of successful planner episodes to save in this run.")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--wrist-width", type=int)
    p.add_argument("--wrist-height", type=int)
    calibration = p.add_mutually_exclusive_group()
    calibration.add_argument(
        "--calibration",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "calibrations/station/local-cameras.json",
        help="Camera JSON from classic.calibrate.",
    )
    calibration.add_argument(
        "--no-calibration", dest="calibration", action="store_const", const=None,
        help="Use the nominal camera poses and fields of view.",
    )
    p.add_argument("--actuators", type=Path, default=DEFAULT_PROFILE,
                   help="Compact actuator TOML or SAGE per-joint JSON overrides.")
    p.add_argument("--physics-hz", type=int, default=210)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--domain-randomization", action="store_true",
                   help="Record varied overhead and wrist views at 640 by 360.")
    p.add_argument("--gripper-wrench", action=argparse.BooleanOptionalAction, default=None,
                   help="Apply a seeded force and torque during planner motion.")
    p.add_argument("--wrench-profile", choices=("wrist", "gripper-v03"), default="wrist",
                   help="Select the wrist disturbance or reproduce the original gripper schedule.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--shape", choices=["mixed", "2-2-2", "4-2-1", "2-2-4"],
        help="Set the shape of all arena and plate bricks.",
    )
    p.add_argument("--brick-color")
    p.add_argument("--plate-color")
    p.add_argument(
        "--inspection",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Override the sampled inspection point in the table frame, in metres.",
    )
    p.add_argument("--inspection-camera", choices=["side", "overhead"], default="side")
    p.add_argument("--d415-vfov", type=float, default=43.0)
    p.add_argument("--wrist-vfov", type=float, default=60.0)
    p.add_argument(
        "--lighting", type=Path, default=Path(__file__).with_name("lighting.toml")
    )
    p.add_argument("--device", default="cuda:0")
    from teleop import add_leader_args

    add_leader_args(p)
    args = p.parse_args(argv)
    cloud = args.profile == "cloud"
    if args.episodes is not None and (args.episodes < 1 or args.mode != "planner"):
        p.error("--episodes needs planner mode and a positive count.")
    if args.envs is None:
        args.envs = 8 if cloud and args.mode == "planner" else 1
    for name in ("envs", "width", "height", "wrist_width", "wrist_height"):
        value = getattr(args, name)
        if value is not None and value < 1:
            p.error(f"--{name.replace('_', '-')} must be positive.")
    if not 60 <= args.physics_hz <= 1000:
        p.error("Select a physics rate from 60 to 1000 Hz.")
    if not 1 <= args.fps <= 60:
        p.error("Select a frame rate from 1 to 60.")
    try:
        args.actuator_profile = load_profile(args.actuators)
    except (OSError, ValueError) as exc:
        p.error(f"--actuators {args.actuators}: {exc}")
    if not all(0 < angle < 180 for angle in [args.d415_vfov, args.wrist_vfov]):
        p.error("The vertical fields of view must be between 0 and 180 degrees.")
    if args.inspection is not None and not np.isfinite(args.inspection).all():
        p.error("The inspection coordinates must be finite.")
    if args.mode == "sim-teleop" and (
        args.envs != 1 or not args.leader_port or not args.leader_id
    ):
        p.error("Sim teleop needs one environment, --leader-port, and --leader-id.")
    args.camera_calibration = {}
    if args.calibration is not None:
        try:
            args.camera_calibration = load_camera_calibration(args.calibration)
        except (OSError, ValueError) as exc:
            p.error(f"--calibration {args.calibration}: {exc}")
    if args.gripper_wrench is None:
        args.gripper_wrench = args.domain_randomization and args.mode == "planner"
    if args.gripper_wrench and args.mode != "planner":
        p.error("--gripper-wrench needs a planner trajectory.")
    args.shape = args.shape or ("mixed" if args.domain_randomization else "2-2-2")
    args.camera_sizes = {}
    for name in (("overhead", "wrist") if args.domain_randomization else CLASSIC_NAMES):
        width, height = (640, 360) if args.domain_randomization else (1280, 720)
        if name == "wrist":
            width = args.wrist_width or args.width or width
            height = args.wrist_height or args.height or height
        else:
            width = args.width or width
            height = args.height or height
        args.camera_sizes[name] = width, height
    return args


def metadata(sim, args, i):
    station = sim.layouts[i]
    return {
        "source": args.mode,
        "brick_color": station["bricks"][0]["color"],
        "plate_color": station["plates"][0]["color"],
        "fps": args.fps,
        "physics_hz": args.physics_hz,
        "control_hz": args.fps,
        "actuator_profile": sim.actuator_profile,
        "station": station,
        "inspection_xyz": station["inspection_xyz"],
        "inspection_camera": args.inspection_camera,
    }


def run_planner(sim, args):
    from planner import DISTRACTOR_TOLERANCE_M, PRESENTATION_TOLERANCE_M, grasp_geometry, plan
    from record import Episode
    from so101_joints import normalized

    recordings, plans, failures, other_starts = {}, {}, {}, {}
    try:
        for i, info in enumerate(sim.layouts[:args.envs]):
            initial = sim.truth(i)
            pose = initial["brick_xyz_wxyz"]
            other_starts[i] = initial["other_bricks_xyz_wxyz"][:, :3]
            size = info["bricks"][0]["size"]
            try:
                if not info["settled"]:
                    raise ValueError("The bricks did not settle in their starting areas.")
                yaw, size = grasp_geometry(pose[3:], size)
                drop = None
                if args.task == "pick-place":
                    drop = [*info["plates"][0]["drop_xy"], 0.006 + size[2] / 2]
                plans[i] = plan(
                    pose[:3],
                    yaw,
                    size,
                    info["inspection_xyz"],
                    drop,
                    sim.joints()[i],
                    fps=args.fps, task=args.task,
                )
                if args.domain_randomization:
                    from planner import vary_motion

                    info["motion_variation"] = vary_motion(plans[i], info["seed"], args.fps)
                if args.gripper_wrench:
                    sim.plan_gripper_wrench(i, len(plans[i]))
                recordings[i] = Episode(args.output, dict(metadata(sim, args, i), task=args.task))
            except ValueError as exc:
                failures[i] = str(exc)
        last_stage = {}
        # Read the observation after the last pick action before publishing the episode.
        steps = max(map(len, plans.values()), default=0)
        for k in range(steps + int(args.task == "pick")):
            targets = sim.joints()
            for i, writer in list(recordings.items()):
                terminal_pick = args.task == "pick" and k == len(plans[i])
                stage, q = plans[i][-1 if terminal_pick else k]
                state, images, truth = sim.read(i)
                pos = truth["brick_xyz_wxyz"][:3]
                travel = np.linalg.norm(truth["other_bricks_xyz_wxyz"][:, :3] - other_starts[i], axis=1)
                if not np.all(travel <= DISTRACTOR_TOLERANCE_M):
                    failures[i] = "The gripper moved the other brick."
                    writer.abort()
                    del recordings[i]
                    continue
                if stage != last_stage.get(i):
                    print(
                        f"Environment {i}, frame {k}, {stage}, brick {pos}", flush=True
                    )
                if (
                    (terminal_pick or (stage == "place" and last_stage.get(i) == "pick"))
                    and not np.linalg.norm(pos - sim.layouts[i]["inspection_xyz"]) <= PRESENTATION_TOLERANCE_M
                ):
                    failures[i] = f"Brick missed inspection: {pos.tolist()}"
                    writer.abort()
                    del recordings[i]
                    continue
                last_stage[i] = stage
                writer.add(stage, state, normalized(q), images, sim.elapsed_ticks / args.physics_hz, truth)
                if terminal_pick:
                    print(f"Saved {writer.finish()}  presented brick xyz={pos}", flush=True)
                    del recordings[i]
                else:
                    targets[i] = q
            if not recordings:
                break
            sim.step(targets)
        for i, writer in recordings.items():
            pose = sim.truth(i)["brick_xyz_wxyz"]
            pos = pose[:3]
            info = sim.layouts[i]
            size = info["bricks"][0]["size"]
            plate = info["plates"][0]
            axes = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
            half_height = np.abs(axes[2]) @ size / 2
            # Maximum horizontal radius of the eight rotated bounding-box corners.
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            offsets = (corners * size / 2) @ axes[:2].T
            supported_radius = min(plate["size"][:2]) / 2 - np.linalg.norm(offsets, axis=1).max()
            expected_z = 0.006 + half_height
            speed = sim.brick_speed(i)
            jaw = sim.joints()[i, -1]
            if (
                np.linalg.norm(pos[:2] - plate["xy"]) > supported_radius
                or abs(pos[2] - expected_z) > 0.006
                or speed > 0.025
                or jaw < 0.34
            ):
                failures[i] = (
                    f"Brick did not settle on the plate: xyz={pos}, speed={speed:.3f}, jaw={jaw:.3f}"
                )
                writer.abort()
            else:
                print(f"Saved {writer.finish()}  final brick xyz={pos}", flush=True)
        if failures:
            message = f"Rejected {len(failures)} of {args.envs} demonstrations: {failures}"
            if args.episodes is None:
                raise RuntimeError(message)
            print(message, flush=True)
        return args.envs - len(failures)
    finally:
        for writer in recordings.values():
            writer.abort()


def collect_planner_episodes(args, station_type):
    from argparse import Namespace

    remaining = args.episodes if args.episodes is not None else args.envs
    seed = args.seed
    sim = None
    while remaining:
        batch = Namespace(**vars(args))
        batch.envs = min(args.envs, remaining)
        batch.seed = seed
        print(f"Planner batch starts at seed {seed} with {batch.envs} environments. "
              f"{remaining} successful episodes remaining.", flush=True)
        if sim is None:
            sim = station_type(batch)
        else:
            sim.reset(batch)
            print(f"Planner reset complete for seed {seed}.", flush=True)
        remaining -= run_planner(sim, batch)
        seed += batch.envs


def main():
    args = options()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.mode == "planner"})
    try:
        from isaacsim.core.version import get_version

        version = get_version()
        if version[2:4] != ("6", "2"):
            raise RuntimeError(f"Use Isaac Sim 6.2. Found {version[0]}.")
        from station import Station

        if args.mode == "planner":
            collect_planner_episodes(args, Station)
        else:
            from teleop import run_sim_teleop

            sim = Station(args)
            run_sim_teleop(sim, args, metadata(sim, args, 0), idle=sim.render)
    except BaseException:
        import traceback

        import omni.kit.app

        traceback.print_exc()
        omni.kit.app.get_app().post_uncancellable_quit(1)
        raise
    finally:
        # All HDF5 and device handles are closed before Kit exits.
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
