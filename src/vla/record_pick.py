"""Record "pick up a brick" demos with a scripted reset: both arms go to the same home pose before every episode.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/record_pick.py                       # appends to ~/vla-recordings/pick
  $PY src/vla/record_pick.py --name pick --home -3,-99,100,-58,-53,29

Each cycle (default; --pick-only gives the old pick + put-back loop):
  1. RESET (hands off the leader): leader and follower glide together to the home pose, then the leader goes limp.
  2. WAIT: put a brick on the table by hand, hands out of view, space = GO.
  3. GO, recorded: teleoperate. Pick the brick, lift it ~5 cm, hold still. Ends and is kept by itself (PickJudge),
     or space/Enter = keep, d/Backspace = discard, q = quit (discards the open episode).
     After --max-seconds the episode stops and waits for keep/discard.
  4. Kept -> scripted, not recorded (let go of the leader: it holds its pose):
     raise, glide to `inspect`, full wrist-roll sweep saving the inspection camera views to <name>_inspect/,
     glide over the plate (green = good; press b during the sweep = defect -> blue), open, back to 1.
     Discarded -> teleop on, fix the scene, open the gripper, space = reset.
Home pose: "home" in poses.json (the leader's folded rest pose, so it does not drop when its torque goes off).
Data: LeRobot v3 dataset, Studio camera names, 1280x720 like Studio's own recordings (importable into Studio).
Train-ready via prepare_dataset.py --src ~/vla-recordings/<name>. Close any Studio session first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_SIZE, STUDIO_CAMERA_MAP, resize_frame  # noqa: E402
from move_to_start import JOINTS, read_state  # noqa: E402
from run_policy import find_one, make_robot  # noqa: E402

TASK_PICK = "pick up a brick"
LEADER_SERIAL = "5C93149332"
SHORT_TO_STUDIO = {v: k for k, v in STUDIO_CAMERA_MAP.items()}   # overhead -> "overhead camera " etc.
FPS = 30
STORE_SIZE = (1280, 720)   # same as Studio recordings
POSES = json.loads((Path(__file__).resolve().parent / "poses.json").read_text())
HOME = [POSES["home"][j] for j in JOINTS]
INSPECT = np.array([POSES["inspect"][j] for j in JOINTS])
PLACE = {"good": np.array([POSES["place_good"][j] for j in JOINTS]),
         "defect": np.array([POSES["place_defect"][j] for j in JOINTS])}
ROLL_LO, ROLL_HI = POSES["inspect_roll_sweep"]
N_VIEWS = int(POSES.get("inspect_views", 12))
CROP_X, CROP_Y, CROP_S = POSES["inspection_crop_xywh_1280x720"][:3]
RAISE = 12.0          # shoulder_lift units: lift the brick clear of the table / plate rim before gliding
GRIP_OPEN = 45.0      # drop: wider than the ~30 used in the demos
GRIP_SQUEEZE = 5.0    # carry: command this much below where the gripper stopped on the brick
MAX_SPEED = 60.0      # normalized units per second for scripted glides


def features(size):
    w, h = size
    names = [f"{j}.pos" for j in JOINTS]
    f = {"observation.state": {"dtype": "float32", "shape": (6,), "names": names},
         "action": {"dtype": "float32", "shape": (6,), "names": names}}
    for studio in SHORT_TO_STUDIO.values():
        f[f"observation.images.{studio}"] = {"dtype": "video", "shape": (h, w, 3),
                                             "names": ["height", "width", "channels"]}
    return f


def open_dataset(root: Path, size):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    info = root / "meta/info.json"
    if info.exists() and json.loads(info.read_text()).get("total_episodes", 0) == 0:
        shutil.rmtree(root)   # left over from a run stopped before its first kept episode
    if info.exists():
        ds =LeRobotDataset.resume(repo_id=f"local/{root.name}", root=root, streaming_encoding=True)
        print(f"resuming {root}: {ds.num_episodes} episodes so far", flush=True)
        return ds
    return LeRobotDataset.create(repo_id=f"local/{root.name}", root=root, fps=FPS, features=features(size),
                                 robot_type="SO101_Follower", use_videos=True, streaming_encoding=True)


class PickJudge:
    """Ends a pick episode by itself: the gripper closes on a brick (stops in the holding range; an empty gripper
    closes further), the arm then moves (lift), then everything is still for `still_s`.
    Checked on pick_v1: open 30, holding a Duplo 2x2 ~17, empty close 8-13."""

    def __init__(self, hold=(14.0, 26.0), lift_min=6.0, still_s=1.0, fps=FPS):
        self.hold, self.lift_min, self.n_still = hold, lift_min, int(still_s * fps)
        self.hist: list[np.ndarray] = []
        self.close_pose = None
        self.moved = False

    def update(self, state: np.ndarray) -> tuple[str, bool]:
        self.hist = (self.hist + [state])[-self.n_still:]
        g = state[5]
        recent = np.stack(self.hist)
        g_settled = len(self.hist) >= 10 and np.ptp(recent[-10:, 5]) < 1.0
        if g > self.hold[1] + 2:                      # open (again): a new grasp may follow
            self.close_pose, self.moved = None, False
            return "gripper open", False
        if g < self.hold[0] and g_settled:
            return "EMPTY GRIP? (closed past a brick)", False
        if self.close_pose is None and self.hold[0] <= g <= self.hold[1] and g_settled:
            self.close_pose = state[:5].copy()
        if self.close_pose is None:
            return "closing", False
        if np.abs(state[:5] - self.close_pose).max() > self.lift_min:
            self.moved = True
        if not self.moved:
            return "holding brick: lift it", False
        still = len(self.hist) == self.n_still and np.ptp(recent, axis=0).max() < 1.0
        if still:
            return "GOOD: lifted and still", True
        return "lifted: hold still", False


def to_dict(pose):
    return {f"{j}.pos": float(v) for j, v in zip(JOINTS, pose)}


def leader_pose(leader) -> np.ndarray:
    a = leader.get_action()
    return np.array([a[f"{j}.pos"] for j in JOINTS], dtype=float)


def reset(robot, leader, home: np.ndarray, seconds: float, show):
    """Glide follower and leader together to `home`, then release the leader."""
    bus = leader.bus
    lstart = leader_pose(leader)
    bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, lstart)})   # no jump on enable
    bus.enable_torque()
    fstart = read_state(robot)
    n = int(seconds * FPS)
    for i in range(1, n + 1):
        s = i / n
        s = 3 * s**2 - 2 * s**3
        robot.send_action(to_dict(fstart + (home - fstart) * s))
        bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, lstart + (home - lstart) * s)})
        show("RESET - hands off the leader", None)
        time.sleep(1 / FPS)
    time.sleep(0.5)
    bus.disable_torque()
    err = np.abs(read_state(robot) - home).max()
    lerr = np.abs(leader_pose(leader) - home).max()
    print(f"reset done: follower max error {err:.1f}, leader {lerr:.1f}", flush=True)
    return err, lerr


def lock_leader(leader):
    """Hold the leader where it is (torque on, goal = present pose) so Peter can let go of it."""
    pose = leader_pose(leader)
    leader.bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, pose)})
    leader.bus.enable_torque()


def park_leader(leader, home: np.ndarray, seconds: float = 3.0):
    """Glide a torqued (locked) leader to home before its torque goes off, so it does not fall."""
    start = leader_pose(leader)
    n = int(seconds * FPS)
    for i in range(1, n + 1):
        u = i / n
        u = 3 * u**2 - 2 * u**3
        leader.bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, start + (home - start) * u)})
        time.sleep(1 / FPS)
    time.sleep(0.5)


class Abort(Exception):
    pass


class Script:
    """Scripted follower moves with the preview window kept alive. q aborts (follower holds where it is),
    b marks the brick as a defect (goes to the blue plate)."""

    def __init__(self, robot, show):
        self.robot, self.show = robot, show
        self.cmd = read_state(robot).astype(float)
        self.label = "good"
        self.obs = None

    def tick(self, status):
        self.obs = self.robot.get_observation()
        k = self.show(f"{status}   [{self.label.upper()}]  b=defect q=stop", self.obs)
        if k == ord("b"):
            self.label = "defect"
        elif k == ord("g"):
            self.label = "good"
        elif k == ord("q"):
            raise Abort

    def glide(self, target, status, min_s=0.6):
        start, target = self.cmd.copy(), np.asarray(target, float)
        n = max(1, int(max(min_s, np.abs(target - start).max() / MAX_SPEED) * FPS))
        for i in range(1, n + 1):
            tick = time.perf_counter()
            u = i / n
            self.cmd = start + (target - start) * (3 * u**2 - 2 * u**3)
            self.robot.send_action(to_dict(self.cmd))
            self.tick(status)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))

    def wait(self, seconds, status):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            tick = time.perf_counter()
            self.robot.send_action(to_dict(self.cmd))
            self.tick(status)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))


def inspect_and_place(robot, show, out: Path, episode: int, grip_cmd: float) -> str:
    """Raise, glide to INSPECT, full roll sweep saving side-camera views, place on the plate for the label."""
    from inspect_pose import find_brick

    sc = Script(robot, show)
    grip = min(grip_cmd, read_state(robot)[5] - GRIP_SQUEEZE)   # keep at least the squeeze used in the demo
    up = sc.cmd.copy()
    up[1] -= RAISE
    up[5] = grip
    sc.glide(up, "raise")
    insp = INSPECT.copy()
    insp[5] = grip
    sc.glide(insp, "to inspect", min_s=2.0)
    ep_dir = out / f"ep_{episode:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    views = []
    for v, roll in enumerate(np.linspace(ROLL_LO, ROLL_HI, N_VIEWS)):
        tgt = insp.copy()
        tgt[4] = roll
        sc.glide(tgt, f"sweep {v + 1}/{N_VIEWS}")
        sc.wait(0.35, f"sweep {v + 1}/{N_VIEWS}")
        img = cv2.cvtColor(sc.obs["side"], cv2.COLOR_RGB2BGR)
        name = f"view_{v:02d}"
        cv2.imwrite(str(ep_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(ep_dir / f"{name}_crop.png"),
                    img[CROP_Y:CROP_Y + CROP_S, CROP_X:CROP_X + CROP_S])
        views.append({"file": f"{name}.jpg", "roll": round(float(read_state(robot)[4]), 1),
                      "brick": find_brick(img, 913.0)})
    label = sc.label
    place = PLACE[label].copy()
    place[5] = grip
    above = place.copy()
    above[1] -= RAISE
    sc.glide(above, f"to {label} plate", min_s=2.0)
    sc.glide(place, "lower")
    opened = place.copy()
    opened[5] = GRIP_OPEN
    sc.glide(opened, "drop", min_s=0.5)
    sc.wait(0.4, "drop")
    above[5] = GRIP_OPEN
    sc.glide(above, "up")
    (ep_dir / "meta.json").write_text(json.dumps(
        {"episode": episode, "label": sc.label, "label_at_place": label, "t": time.time(),
         "crop_xywh": [CROP_X, CROP_Y, CROP_S], "views": views}, indent=1))
    in_crop = sum(1 for v in views if v["brick"] and v["brick"]["in_crop"])
    print(f"inspected ep {episode}: {len(views)} views ({in_crop} with the brick in the crop), "
          f"placed {label} -> {ep_dir}", flush=True)
    return label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="pick")
    ap.add_argument("--root", default=str(Path.home() / "vla-recordings"))
    ap.add_argument("--home", default=",".join(f"{v:g}" for v in HOME),
                    help="home pose, 6 normalized values (pan,lift,elbow,wflex,roll,gripper)")
    ap.add_argument("--reset-seconds", type=float, default=3.0)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument("--pick-only", action="store_true",
                    help="old loop: no scripted inspect/place, put the brick back by teleop after each episode")
    args = ap.parse_args()

    from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    home = np.array([float(v) for v in args.home.split(",")])
    assert home.shape == (6,), "--home needs 6 values"
    ds = open_dataset(Path(args.root).expanduser() / args.name, STORE_SIZE)
    insp_out = Path(args.root).expanduser() / f"{args.name}_inspect"

    robot = make_robot(("overhead", "wrist", "side"), None, max_rel=25.0, release_torque=False)
    leader = make_teleoperator_from_config(SOLeaderTeleopConfig(
        port=find_one(f"/dev/serial/by-id/*{LEADER_SERIAL}*", "leader arm"), id="leader", use_degrees=False))
    robot.connect()
    leader.connect()

    cv2.namedWindow("record", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("record", 560, 1010)   # cameras stacked vertically: overhead, wrist, side

    def show(status, obs):
        if obs is not None:
            tiles = [cv2.cvtColor(resize_frame(obs[c]), cv2.COLOR_RGB2BGR) for c in ("overhead", "wrist", "side")]
            img = np.vstack(tiles)
        else:
            img = np.zeros((DEFAULT_SIZE[1] * 3, DEFAULT_SIZE[0], 3), np.uint8)
        bar = np.zeros((70, img.shape[1], 3), np.uint8)
        cv2.putText(bar, f"ep {ds.num_episodes}", (12, 28), 0, 0.9, (0, 255, 255), 2)
        cv2.putText(bar, status, (12, 60), 0, 0.75, (0, 255, 255), 2)
        img = np.vstack([bar, img])
        cv2.imshow("record", img)
        return cv2.waitKey(1) & 0xFF

    leader_locked = False
    try:
        while True:
            reset(robot, leader, home, args.reset_seconds, show)
            leader_locked = False
            if not args.pick_only:
                print("put a brick on the table, hands out of view, then space = GO", flush=True)
                k = None
                while k not in (ord(" "), 13, ord("q")):
                    tick = time.perf_counter()
                    k = show("WAIT: brick on table, hands out, space=GO", robot.get_observation())
                    time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
                if k == ord("q"):
                    break
            print(f"GO: episode {ds.num_episodes}", flush=True)
            t0 = time.perf_counter()
            n = 0
            decision = None
            judge = PickJudge()
            while decision is None:
                tick = time.perf_counter()
                act = leader_pose(leader)
                robot.send_action(to_dict(act))
                obs = robot.get_observation()
                state = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)
                frame = {"observation.state": state, "action": act.astype(np.float32), "task": TASK_PICK}
                for short, studio in SHORT_TO_STUDIO.items():
                    frame[f"observation.images.{studio}"] = resize_frame(obs[short], STORE_SIZE)
                ds.add_frame(frame)
                n += 1
                el = time.perf_counter() - t0
                verdict, good = judge.update(state)
                k = show(f"REC {el:4.1f}s  {verdict}   (d=discard)", obs)
                if good:
                    decision = "keep"
                    print("auto: GOOD (closed on brick, lifted, still)", flush=True)
                elif k in (ord(" "), 13):
                    decision = "keep"
                elif k in (ord("d"), 8):
                    decision = "discard"
                elif k == ord("q"):
                    decision = "quit"
                elif el > args.max_seconds and decision is None:
                    print("max time: keep (space) or discard (d)?", flush=True)
                    while decision is None:
                        k = show("TIME UP  space=keep  d=discard  q=quit", obs)
                        decision = {ord(" "): "keep", 13: "keep", ord("d"): "discard", 8: "discard",
                                    ord("q"): "quit"}.get(k)
                if decision is None:
                    t_rec = time.perf_counter() - t0
                time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
            rate = n / max(t_rec, 1e-3)
            if decision == "keep":
                if not args.pick_only:
                    lock_leader(leader)   # Peter can let go; the leader holds its pose until the next reset
                    leader_locked = True
                ds.save_episode()
                print(f"kept episode {ds.num_episodes - 1}: {n} frames, {rate:.1f} Hz", flush=True)
            else:
                ds.clear_episode_buffer()
                print(f"discarded ({n} frames, {rate:.1f} Hz)", flush=True)
            if decision == "quit":
                break
            if decision == "keep" and not args.pick_only:
                try:
                    inspect_and_place(robot, show, insp_out, ds.num_episodes - 1, float(act[5]))
                except Abort:
                    print("stopped during the scripted part: follower holds where it is", flush=True)
                    break
                continue   # the reset at the top of the loop releases the leader again
            # Not recorded: put the brick back somewhere new, then space starts the reset.
            print("put the brick back, open the gripper, then space = reset", flush=True)
            while True:
                tick = time.perf_counter()
                robot.send_action(to_dict(leader_pose(leader)))
                obs = robot.get_observation()
                k = show("NOT REC: brick back, open gripper, space=reset", obs)
                if k in (ord(" "), 13, ord("q")):
                    break
                time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
            if k == ord("q"):
                break
    finally:
        ds.finalize()
        if leader_locked:
            print("parking the leader at home before its torque goes off", flush=True)
            park_leader(leader, home)
        leader.disconnect()
        robot.disconnect()   # follower torque stays on
        cv2.destroyAllWindows()
        print(f"{ds.num_episodes} episodes in {ds.root}", flush=True)


if __name__ == "__main__":
    main()
