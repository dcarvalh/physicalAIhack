"""Evaluate a pick checkpoint in closed loop on seeded Isaac Sim scenes."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from collect import options
from planner import DISTRACTOR_TOLERANCE_M, PRESENTATION_TOLERANCE_M


def read_reply(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"The policy process closed its output (exit code {process.poll()}).")
    return json.loads(line)


def send(process, request, frames=()):
    process.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
    for frame in frames:
        process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
    process.stdin.flush()
    return read_reply(process)


@contextmanager
def policy_worker(args):
    script = Path(__file__).resolve().parents[1] / "vla/sim_policy.py"
    command = [str(args.policy_python), str(script), "--model", str(args.model),
               "--device", args.policy_device]
    if args.task:
        command += ["--task", args.task]
    if args.n_action_steps:
        command += ["--n-action-steps", str(args.n_action_steps)]
    env = os.environ.copy()
    # Isaac adds its own Python packages and shared libraries to these paths.
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"):
        env.pop(key, None)
    if env.get("ISAAC_PATH"):
        root = str(Path(env["ISAAC_PATH"]).resolve())
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            path for path in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if path and not Path(path).resolve().is_relative_to(root)
        )
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:
        ready = read_reply(proc)
        cameras = ready["cameras"]
        if not ready.get("ready") or not cameras or set(cameras) - {"overhead", "wrist"}:
            raise ValueError(f"This two-view station cannot supply checkpoint cameras {cameras}.")
        yield proc, cameras
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


@contextmanager
def episode_video(path, fps, images):
    """Write the overhead view on the left and the wrist view on the right."""
    import cv2

    overhead = images["overhead_rgb"]
    wrist = images["wrist_rgb"]
    height, width = overhead.shape[0], overhead.shape[1] + wrist.shape[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(prefix=".episode-", dir=path.parent) as temp:
        output = Path(temp) / "episode.mp4"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            command = [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo",
                       "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                       "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                       "-threads", "1", "-preset", "veryfast", "-crf", "18",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        else:
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open the MP4 encoder for {path}.")

        def append(frames):
            rgb = np.concatenate((frames["overhead_rgb"], frames["wrist_rgb"]), axis=1)
            if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                raise ValueError("Both station views must supply consistent uint8 RGB frames.")
            if ffmpeg:
                encoder.stdin.write(rgb.tobytes())
            else:
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        try:
            yield append
        finally:
            if ffmpeg:
                try:
                    encoder.stdin.close()
                finally:
                    code = encoder.wait()
                if code:
                    raise RuntimeError(f"Video encoding failed with status {code} for {path}.")
            else:
                writer.release()
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"The MP4 encoder produced no video for {path}.")
        output.rename(path)


def settled_seeds(sim, station_args, episodes, max_scenes):
    first_seed = station_args.seed
    valid = skipped = 0
    for attempt in range(max_scenes):
        seed = first_seed + attempt
        if attempt:
            station_args.seed = seed
            sim.reset(station_args)
        if not sim.layouts[0]["settled"]:
            skipped += 1
            print(f"Skipped unsettled seed {seed}.", flush=True)
            continue
        yield seed
        valid += 1
        if valid == episodes:
            print(f"Evaluated {valid} settled scenes. Skipped {skipped} unsettled scenes.", flush=True)
            return
    raise RuntimeError(f"Only {valid} of {episodes} requested scenes settled in {max_scenes} attempts.")


def evaluate_scene(sim, process, cameras, max_steps, video_path):
    if not sim.layouts[0]["settled"]:
        raise ValueError("An evaluation episode requires a settled scene.")
    state, images, initial = sim.read()
    with episode_video(video_path, sim.fps, images) as append:
        append(images)
        return run_episode(sim, process, cameras, max_steps, state, images, initial, append)


def run_episode(sim, process, cameras, max_steps, state, images, initial, append):
    layout = sim.layouts[0]
    target = layout["bricks"][0]
    result = {"seed": layout["seed"], "shape": target["shape"], "color": target["color"],
              "steps": 0, "clipped_steps": 0, "min_distance_m": None,
              "present_xyz_m": list(layout["inspection_xyz"]), "final_brick_xyz_m": None,
              "final_distance_m": None, "outcome": "timeout", "success": False,
              "video_frames": 1}
    ack = send(process, {"op": "reset", "seed": layout["seed"], "brick_color": target["color"]})
    if ack != {"ok": True}:
        raise ValueError(f"Unexpected policy reset reply {ack}")
    starts = initial["other_bricks_xyz_wxyz"][:, :3].copy()
    held_frames = 0
    for step in range(1, max_steps + 1):
        frames = [images[name + "_rgb"] for name in cameras]
        height, width = frames[0].shape[:2]
        response = send(process, {"op": "step", "size": [width, height],
                                  "state": state.tolist()}, frames)
        action = np.asarray(response["action"], dtype=float)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("The checkpoint must return six finite joint targets.")
        bounded = np.clip(action, [-100] * 5 + [0], [100] * 6)
        result["clipped_steps"] += int(np.any(action != bounded))
        sim.step_normalized(bounded)
        state, images, truth = sim.read()
        append(images)
        result["video_frames"] += 1
        final_xyz = truth["brick_xyz_wxyz"][:3]
        distance = float(np.linalg.norm(final_xyz - layout["inspection_xyz"]))
        moved = np.linalg.norm(truth["other_bricks_xyz_wxyz"][:, :3] - starts, axis=1)
        if not np.isfinite(distance) or not np.isfinite(moved).all():
            raise ValueError("Invalid simulated brick pose.")
        result["steps"] = step
        result["final_brick_xyz_m"] = final_xyz.tolist()
        result["final_distance_m"] = distance
        best = result["min_distance_m"]
        result["min_distance_m"] = distance if best is None else min(distance, best)
        if (moved > DISTRACTOR_TOLERANCE_M).any():
            result["outcome"] = "distractor_moved"
            break
        held_frames = held_frames + 1 if distance <= PRESENTATION_TOLERANCE_M else 0
        if held_frames >= max(1, round(0.3 * sim.fps)):
            result["success"] = True
            result["outcome"] = "presented"
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--policy-python", required=True, type=Path)
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument("--n-action-steps", type=int, default=0)
    parser.add_argument("--task", help="Override the checkpoint instruction. Supports {brick_color}.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of settled scenes to evaluate.")
    parser.add_argument("--max-scenes", type=int, help="Maximum number of scene seeds to try. Defaults to max(100, 10 × episodes).")
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL report path.")
    parser.add_argument("--video-dir", type=Path, help="Episode videos. Defaults to <report_stem>_videos.")
    args = parser.parse_args()
    video_dir = args.video_dir or args.output.with_name(args.output.stem + "_videos")
    if min(args.episodes, args.max_steps) < 1 or args.seed < 0:
        parser.error("Use positive episode and step counts and a nonnegative seed.")
    max_scenes = max(100, 10 * args.episodes) if args.max_scenes is None else args.max_scenes
    if max_scenes < args.episodes:
        parser.error("--max-scenes must be at least --episodes.")
    if args.output.exists():
        parser.error("Select a new report path.")
    station_args = options(["planner", "--envs", "1", "--domain-randomization", "--no-gripper-wrench",
                            "--seed", str(args.seed), "--output", str(args.output)])
    with policy_worker(args) as (proc, cameras):
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
        try:
            from station import Station

            sim = Station(station_args)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            successes = 0
            with args.output.open("x", encoding="utf-8") as report:
                for seed in settled_seeds(sim, station_args, args.episodes, max_scenes):
                    video = video_dir / f"episode-{seed}.mp4"
                    result = evaluate_scene(sim, proc, cameras, args.max_steps, video)
                    result["video"] = os.path.relpath(video, args.output.parent)
                    result.update(model=str(args.model.resolve()), max_steps=args.max_steps)
                    line = json.dumps(result, allow_nan=False)
                    print(line, file=report, flush=True)
                    print(line, flush=True)
                    successes += result["success"]
            print(f"Presented {successes} of {args.episodes} settled scenes.", flush=True)
        finally:
            app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
