"""Collect simulated pick and place demonstrations."""

import argparse
from pathlib import Path

import numpy as np
from actuator_profile import DEFAULT_PROFILE, load_profile
from camera_calibration import CLASSIC_NAMES, load_camera_calibration
from scipy.spatial.transform import Rotation


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["planner", "sim-teleop"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", choices=["local", "cloud"], default="local")
    p.add_argument("--envs", type=int)
    p.add_argument("--episodes", type=int, help="Number of successful planner episodes to save in this run.")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--wrist-width", type=int)
    p.add_argument("--wrist-height", type=int)
    p.add_argument("--calibration", type=Path, help="Camera JSON from classic.calibrate.")
    p.add_argument("--actuators", type=Path, default=DEFAULT_PROFILE,
                   help="Compact actuator TOML or SAGE per-joint JSON overrides.")
    p.add_argument("--physics-hz", type=int, default=120)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shape", choices=["2-2-2", "4-2-1", "2-2-4"], help="Fix the target shape. The default samples all three shapes.")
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
    profile_size = (640, 480) if cloud else (160, 120)
    args.camera_sizes = {}
    for name in CLASSIC_NAMES:
        width, height = args.camera_calibration.get(name, {}).get("size", profile_size)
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
    from planner import grasp_geometry, plan
    from record import Episode
    from so101_joints import normalized

    recordings, plans, failures, other_starts = {}, {}, {}, {}
    try:
        for i, info in enumerate(sim.layouts):
            initial = sim.truth(i)
            pose = initial["brick_xyz_wxyz"]
            other_starts[i] = initial["other_bricks_xyz_wxyz"][:, :3]
            size = info["bricks"][0]["size"]
            plate = info["plates"][0]
            try:
                if not info["settled"]:
                    raise ValueError("The bricks did not settle in their starting areas.")
                yaw, size = grasp_geometry(pose[3:], size)
                drop = [*plate["drop_xy"], 0.006 + size[2] / 2]
                plans[i] = plan(
                    pose[:3],
                    yaw,
                    size,
                    info["inspection_xyz"],
                    drop,
                    sim.joints()[i],
                    fps=args.fps,
                )
                recordings[i] = Episode(args.output, metadata(sim, args, i))
            except ValueError as exc:
                failures[i] = str(exc)
        last_stage = {}
        for k in range(max(map(len, plans.values()), default=0)):
            targets = sim.joints()
            for i, writer in list(recordings.items()):
                stage, q = plans[i][k]
                state, images, truth = sim.read(i)
                pos = truth["brick_xyz_wxyz"][:3]
                if (
                    (np.linalg.norm(truth["other_bricks_xyz_wxyz"][:, :3] - other_starts[i], axis=1) > 0.012).any()
                ):
                    failures[i] = "The gripper moved the other brick."
                    writer.abort()
                    del recordings[i]
                    continue
                if stage != last_stage.get(i):
                    print(
                        f"Environment {i}, frame {k}, {stage}, brick {pos}", flush=True
                    )
                if (
                    stage == "place"
                    and last_stage[i] == "pick"
                    and np.linalg.norm(pos - sim.layouts[i]["inspection_xyz"]) > 0.016
                ):
                    failures[i] = f"Brick missed inspection: {pos.tolist()}"
                    writer.abort()
                    del recordings[i]
                    continue
                last_stage[i] = stage
                writer.add(stage, state, normalized(q), images, sim.elapsed_ticks / args.physics_hz, truth)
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
            message = f"Rejected {len(failures)} of {sim.n} demonstrations: {failures}"
            if args.episodes is None:
                raise RuntimeError(message)
            print(message, flush=True)
        return sim.n - len(failures)
    finally:
        for writer in recordings.values():
            writer.abort()


def collect_planner_episodes(args, station_type):
    import gc
    from argparse import Namespace

    import omni.usd

    remaining = args.episodes if args.episodes is not None else args.envs
    seed = args.seed
    while remaining:
        batch = Namespace(**vars(args))
        batch.envs = min(args.envs, remaining)
        batch.seed = seed
        print(f"Planner batch starts at seed {seed} with {batch.envs} environments. "
              f"{remaining} successful episodes remaining.", flush=True)
        sim = station_type(batch)
        remaining -= run_planner(sim, batch)
        seed += batch.envs
        if remaining:
            # Release the cameras before removing their USD render products.
            sim.release_scene()
            del sim
            gc.collect()
            if not omni.usd.get_context().new_stage():
                raise RuntimeError("Could not create the next episode stage.")


def main():
    args = options()
    from importlib.metadata import PackageNotFoundError, version

    try:
        use_native = int(version("isaacsim").split(".")[0]) == 6
    except PackageNotFoundError:
        use_native = False
    if use_native:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": args.mode == "planner"})
    else:
        from isaaclab.app import AppLauncher

        app = AppLauncher(
            headless=args.mode == "planner",
            enable_cameras=True,
            device=args.device,
            fast_shutdown=True,
        ).app
    try:
        if use_native:
            from station62 import Station
        else:
            from station import Station
        if args.mode == "planner":
            collect_planner_episodes(args, Station)
        else:
            from teleop import run_sim_teleop

            sim = Station(args)
            idle = sim.render if use_native else sim.physics.render
            run_sim_teleop(sim, args, metadata(sim, args, 0), idle=idle)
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
