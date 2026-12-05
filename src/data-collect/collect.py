"""Collect one simulated pick and place demonstration per environment."""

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
    p.add_argument("--shape", choices=["2-2-2", "4-2-1"], default="2-2-2")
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
    if args.envs is None:
        args.envs = 8 if cloud and args.mode == "planner" else 1
    for name in ("envs", "width", "height", "wrist_width", "wrist_height"):
        value = getattr(args, name)
        if value is not None and value < 1:
            p.error(f"--{name.replace('_', '-')} must be positive.")
    if not 60 <= args.physics_hz <= 1000:
        p.error("Select a physics rate from 60 to 1000 Hz.")
    if not 1 <= args.fps <= 60 or args.physics_hz % args.fps:
        p.error("Select a frame rate from 1 to 60 that divides the physics rate.")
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
        "actuator_profile": sim.actuator_profile,
        "station": station,
        "inspection_xyz": station["inspection_xyz"],
        "inspection_camera": args.inspection_camera,
    }


def run_planner(sim, args):
    from planner import BASE, plan
    from record import Episode
    from station import normalized

    recordings, plans, failures, other_starts = {}, {}, {}, {}
    try:
        for i, info in enumerate(sim.layouts):
            initial = sim.truth(i)
            pose = initial["brick_xyz_wxyz"]
            other_starts[i] = initial["other_brick_xyz_wxyz"][:3]
            size = info["bricks"][0]["size"]
            yaw = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_euler("zyx")[0]
            plate = info["plates"][0]
            drop_xy = np.array(plate["xy"])
            if plate["color"] == "blue":
                # The near side of the blue plate is within reach.
                base_to_plate = drop_xy - BASE[:2]
                drop_xy -= 0.060 * base_to_plate / np.linalg.norm(base_to_plate)
            drop = [*drop_xy, 0.006 + size[2] / 2]
            try:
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
                    np.linalg.norm(truth["other_brick_xyz_wxyz"][:3] - other_starts[i])
                    > 0.012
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
                writer.add(stage, state, normalized(q), images, k / args.fps, truth)
                targets[i] = q
            if not recordings:
                break
            sim.step(targets)
        for i, writer in recordings.items():
            pos = sim.truth(i)["brick_xyz_wxyz"][:3]
            info = sim.layouts[i]
            size = info["bricks"][0]["size"]
            plate = info["plates"][0]
            supported_radius = min(plate["size"][:2]) / 2 - np.linalg.norm(size[:2]) / 2
            expected_z = 0.006 + size[2] / 2
            speed = sim.bricks[0].data.root_lin_vel_w[i].norm().item()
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
            raise RuntimeError(
                f"Rejected {len(failures)} of {sim.n} demonstrations: {failures}"
            )
    finally:
        for writer in recordings.values():
            writer.abort()


def main():
    args = options()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=args.mode == "planner",
        enable_cameras=True,
        device=args.device,
        fast_shutdown=True,
    ).app
    try:
        from station import Station

        sim = Station(args)
        if args.mode == "planner":
            run_planner(sim, args)
        else:
            from teleop import run_sim_teleop

            run_sim_teleop(sim, args, metadata(sim, args, 0), idle=sim.physics.render)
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
