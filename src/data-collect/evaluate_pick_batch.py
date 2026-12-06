"""Evaluate SmolVLA or Diffusion on fixed batches of settled scenes with two-view videos."""

import argparse
from collections import deque
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from collect import options
from evaluate_pick import episode_video, read_reply, send
from planner import DISTRACTOR_TOLERANCE_M, PRESENTATION_TOLERANCE_M
from so101_joints import LOW, HIGH


@contextmanager
def worker(args):
    script = args.policy_script or Path(__file__).resolve().parents[1] / "vla/sim_policy_chunks.py"
    command = [str(args.policy_python), str(script), "--model", str(args.model),
               "--device", args.policy_device, "--n-action-steps", str(args.n_action_steps)]
    if args.task:
        command.extend(["--task", args.task])
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"):
        env.pop(key, None)
    if env.get("ISAAC_PATH"):
        root = Path(env["ISAAC_PATH"]).resolve()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            path for path in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if path and not Path(path).resolve().is_relative_to(root))
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as process:
        try:
            ready = read_reply(process)
            if not ready.get("ready") or set(ready["cameras"]) != {"overhead", "wrist"}:
                raise ValueError(f"Unexpected worker reply {ready}.")
            args.history = ready["history"]
            args.batched = ready["batched"]
            yield process, ready["cameras"]
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


class BrickTracker:
    """Estimate grasp identity from measured jaw, gripper, and loose-brick poses."""

    def __init__(self, layout, state, truth):
        self.bricks = layout["bricks"]
        self.initial_z = self.positions(truth)[:, 2].copy()
        self.rise = np.zeros(len(self.bricks))
        self.start_jaw = float(state[5])
        self.previous_candidate = None
        self.consecutive = 0
        self.targets = []
        self.first_close = None

    def positions(self, truth):
        return np.vstack((truth["brick_xyz_wxyz"][:3],
                          truth["other_bricks_xyz_wxyz"][:len(self.bricks) - 1, :3]))

    def observe(self, state, truth, step):
        from scipy.spatial.transform import Rotation

        pos = self.positions(truth)
        self.rise = np.maximum(self.rise, pos[:, 2] - self.initial_z)
        gripper = truth["gripper_xyz_wxyz"]
        rotation = Rotation.from_quat(np.roll(gripper[3:], -1))
        # The planner places the brick center 97 mm below the wrist-roll link.
        center = gripper[:3] + rotation.apply([0.008, 0, -0.097])
        delta = pos - center
        nearest = int(np.linalg.norm(delta, axis=1).argmin())
        dxy = float(np.linalg.norm(delta[nearest, :2]))
        dz = float(abs(delta[nearest, 2]))
        closed = self.start_jaw - float(state[5]) >= 5
        nearby = dxy <= .032 and dz <= .025
        if closed and self.first_close is None:
            self.first_close = dict(step=step, nearest_index=nearest, horizontal_m=dxy,
                                    vertical_m=dz, within_gate=nearby)
        candidate = nearest if closed and nearby else None
        self.consecutive = self.consecutive + 1 if candidate == self.previous_candidate else 1
        self.previous_candidate = candidate
        if candidate is not None and self.consecutive >= 3:
            if not self.targets or self.targets[-1]["index"] != candidate:
                self.targets.append(dict(index=candidate, first_step=step - 2))

    def result(self):
        cells = [any(np.linalg.norm(np.asarray(brick["xy"]) - [0.190, y]) < .004
                     for brick in self.bricks) for y in (-.038, .044)]
        return dict(both_eligible_cells=all(cells), first_jaw_closure=self.first_close,
                    estimated_target_sequence=self.targets,
                    arena_brick_motion=[dict(index=i, shape=b["shape"], color=b["color"],
                                             initial_height_m=float(self.initial_z[i]), max_rise_m=float(self.rise[i]))
                                        for i, b in enumerate(self.bricks)])


@dataclass
class Episode:
    state: np.ndarray
    images: dict
    starts: np.ndarray
    append: object
    result: dict
    held: np.ndarray
    actions: deque = field(default_factory=deque)

    history: int = 1
    previous: tuple | None = None
    tracker: BrickTracker | None = None

    def advance(self, sim, lane, step):
        if self.history == 2:
            self.previous = self.state, self.images
        self.state, self.images, truth = sim.read(lane)
        self.append(self.images)
        if self.tracker is not None:
            self.tracker.observe(self.state, truth, step)
        r = self.result
        r["video_frames"] += 1
        xyz = truth["brick_xyz_wxyz"][:3]
        distance = float(np.linalg.norm(xyz - r["present_xyz_m"]))
        moved = np.linalg.norm(truth["other_bricks_xyz_wxyz"][:, :3] - self.starts, axis=1)
        if not np.isfinite(distance) or not np.isfinite(moved).all():
            raise ValueError("Invalid simulated brick pose.")
        r.update(steps=step, final_brick_xyz_m=xyz.tolist(), final_distance_m=distance)
        r["min_distance_m"] = distance if r["min_distance_m"] is None else min(distance, r["min_distance_m"])
        bricks = sim.layouts[lane]["bricks"]
        arena_xyz = np.vstack((xyz, truth["other_bricks_xyz_wxyz"][:len(bricks) - 1, :3]))
        distances = np.linalg.norm(arena_xyz - r["present_xyz_m"], axis=1)
        nearest = int(distances.argmin())
        closest = float(distances[nearest])
        identity = {"index": nearest, "shape": bricks[nearest]["shape"], "color": bricks[nearest]["color"]}
        r.update(final_closest_distance_m=closest, final_closest_brick=identity)
        if r["min_closest_distance_m"] is None or closest < r["min_closest_distance_m"]:
            r.update(min_closest_distance_m=closest, min_closest_brick=identity)
        if (moved > DISTRACTOR_TOLERANCE_M).any() and r["distractor_moved_step"] is None:
            r.update(outcome="distractor_moved", distractor_moved_step=step)
        self.held = np.where(distances <= PRESENTATION_TOLERANCE_M, self.held + 1, 0)
        presented = np.flatnonzero(self.held >= max(1, round(0.3 * sim.fps)))
        if not len(presented):
            return False
        winner = int(presented[0])
        r.update(any_brick_success=True, presented_brick={"index": winner, "shape": bricks[winner]["shape"],
                                                        "color": bricks[winner]["color"]})
        if winner == 0 and r["distractor_moved_step"] is None:
            r.update(outcome="presented", success=True)
        return True

    def request(self, cameras):
        current = self.state, self.images
        observations = [self.previous or current, current] if self.history == 2 else [current]
        frames = [images[name + "_rgb"] for _, images in observations for name in cameras]
        height, width = frames[0].shape[:2]
        return {"op": "chunk", "seed": self.result["seed"],
                "brick_color": self.result["color"], "state": self.state.tolist(),
                "history": [state.tolist() for state, _ in observations], "size": [width, height]}, frames

    def add_actions(self, chunk):
        chunk = np.asarray(chunk, dtype=float)
        if chunk.ndim != 2 or not len(chunk) or chunk.shape[1] != 6 or not np.isfinite(chunk).all():
            raise ValueError("Expected a chunk of six finite joint targets per step.")
        self.actions.extend(chunk)

    def action(self, process, cameras):
        if not self.actions:
            request, frames = self.request(cameras)
            self.add_actions(send(process, request, frames)["actions"])
        action = self.actions.popleft()
        lower = np.array([-100] * 5 + [0])
        bounded = np.clip(action, lower, 100)
        self.result["clipped_steps"] += int(np.any(action != bounded))
        return LOW + (bounded - lower) / (100 - lower) * (HIGH - LOW)


def run_wave(sim, lanes, args, process, cameras, video_dir):
    episodes = {}
    with ExitStack() as stack:
        for i in lanes:
            layout = sim.layouts[i]
            if not layout["settled"]:
                raise ValueError("Only settled scenes can run.")
            seed = layout["seed"]
            brick = layout["bricks"][0]
            state, images, truth = sim.read(i)
            video = video_dir / f"episode-{seed}.mp4"
            append = stack.enter_context(episode_video(video, sim.fps, images))
            append(images)
            result = dict(seed=seed, shape=brick["shape"], color=brick["color"],
                          steps=0, clipped_steps=0, min_distance_m=None,
                          present_xyz_m=list(layout["inspection_xyz"]), final_brick_xyz_m=None,
                          final_distance_m=None, outcome="timeout", success=False, video_frames=1,
                          video=os.path.relpath(video, args.output.parent), model=str(args.model.resolve()),
                          any_brick_success=False, presented_brick=None, distractor_moved_step=None,
                          min_closest_distance_m=None, min_closest_brick=None,
                          max_steps=args.max_steps, batch_seed=sim.layouts[0]["seed"], batch_envs=sim.n)
            episodes[i] = Episode(state, images, truth["other_bricks_xyz_wxyz"][:, :3].copy(), append, result,
                                  np.zeros(len(layout["bricks"]), dtype=int), history=getattr(args, "history", 1))
            if getattr(args, "track_bricks", False):
                episodes[i].tracker = BrickTracker(layout, state, truth)
        active = list(episodes)
        targets = sim.joints()
        for step in range(1, args.max_steps + 1):
            if not active:
                break
            waiting = [episodes[i] for i in active if not episodes[i].actions]
            if waiting and getattr(args, "batched", False):
                requests, images = zip(*(ep.request(cameras) for ep in waiting), strict=True)
                chunks = send(process, {"op": "chunks", "requests": requests},
                              (frame for group in images for frame in group))["chunks"]
                for ep, chunk in zip(waiting, chunks, strict=True):
                    ep.add_actions(chunk)
            for i in active:
                targets[i] = episodes[i].action(process, cameras)
            sim.step(targets)
            active = [i for i in active if not episodes[i].advance(sim, i, step)]
        for ep in episodes.values():
            if ep.tracker is not None:
                ep.result.update(ep.tracker.result())
            if send(process, {"op": "end", "seed": ep.result["seed"]}) != {"ok": True}:
                raise RuntimeError("The policy worker did not release its episode.")
    return [ep.result for ep in episodes.values()]


def evaluate(sim, station_args, args, proc, cameras, report):
    video_dir = args.video_dir or args.output.with_name(args.output.stem + "_videos")
    total = successes = skipped = 0
    for offset in range(0, args.max_scenes, args.envs):
        if offset:
            station_args.seed = args.seed + offset
            sim.reset(station_args)
        lanes = []
        for i in range(min(args.envs, args.max_scenes - offset)):
            layout = sim.layouts[i]
            if layout["seed"] != args.seed + offset + i:
                raise ValueError("The station returned an unexpected seed.")
            if getattr(args, "scene_seeds", None) is not None and layout["seed"] not in args.scene_seeds:
                continue
            if layout["settled"]:
                lanes.append(i)
                if total + len(lanes) == args.episodes:
                    break
            else:
                print(f"Skipped unsettled seed {layout['seed']}.", flush=True)
                skipped += 1
        for row in run_wave(sim, lanes, args, proc, cameras, video_dir):
            line = json.dumps(row, allow_nan=False)
            print(line, file=report, flush=True)
            print(line, flush=True)
            total += 1
            successes += row["success"]
        if total == args.episodes:
            print(f"Presented {successes} of {total} settled scenes. Skipped {skipped} unsettled scenes.", flush=True)
            return
    raise RuntimeError(f"Only {total} of {args.episodes} requested scenes settled in {args.max_scenes} attempts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--policy-python", required=True, type=Path)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--policy-script", type=Path, help="Worker script for this checkpoint architecture.")
    parser.add_argument("--n-action-steps", type=int, default=0, help="Defaults to the checkpoint setting.")
    parser.add_argument("--task")
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--scene-seeds", type=int, nargs="+", help="Evaluate only these specified settled scenes.")
    parser.add_argument("--seed", type=int, default=900000)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--track-bricks", action="store_true", help="Record loose-brick lift and estimated grasp identity.")
    args = parser.parse_args()
    if args.max_scenes is None:
        args.max_scenes = max(100, 10 * args.episodes)
    if min(args.envs, args.max_steps, args.episodes) < 1 or min(args.seed, args.n_action_steps) < 0:
        parser.error("Use positive counts and a nonnegative seed.")
    if args.max_scenes < args.episodes or args.output.exists():
        parser.error("Select a new output file and allow at least one scene per requested episode.")
    station_args = options(["planner", "--envs", str(args.envs), "--domain-randomization", "--no-gripper-wrench",
                            "--seed", str(args.seed), "--output", str(args.output)])
    with worker(args) as (proc, cameras):
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True})
        try:
            from station import Station
            sim = Station(station_args)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as report:
                evaluate(sim, station_args, args, proc, cameras, report)
        finally:
            app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
