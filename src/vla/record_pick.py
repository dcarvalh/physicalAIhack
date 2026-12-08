"""Record "pick up a brick" demos with a scripted reset: both arms go to the same start pose before every episode.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/record_pick.py                       # appends to ~/vla-recordings/pick
  $PY src/vla/record_pick.py --name pick --home -3,-99,100,-58,-53,29

Startup: camera_check.py runs first (cameras live, 1280x720, exposure, sharpness, not moved vs the reference
in runs/camera_check/reference/, inspection crop plain): any FAIL stops here, before anything moves.
Each cycle (default; --pick-only gives the old pick + put-back loop):
  1. RESET (hands off the leader): leader and follower glide together to the start pose (wrist camera looking
     down); the leader stays locked there (it would sag if limp).
  2. WAIT (bell): put a brick on the table by hand, hold the leader, space = GO (releases the leader). GO first re-checks the current frames
     (exposure, sharpness, moved, frozen, crop): on a FAIL it says why and waits; g = go anyway.
  3. GO, recorded: teleoperate. Pick the brick, lift it ~5 cm, hold still. Ends by itself (PickJudge) with a bell, kept at once (KEEP_DELAY_S);
     or k = keep, d/Backspace = discard, r = restart (pick: arms back to start, WAIT again; place: follower
     glides back with the brick, hand-over again), q = quit (discards the open episode).
     After --max-seconds the episode stops and waits for keep/discard.
  4. Kept -> scripted, not recorded (let go of the leader: it holds its pose): raise, glide to `inspect`,
     one inspection camera view saved to <name>_inspect/ (b = mark defect); --sweep = full wrist-roll sweep instead.
  5. The leader glides onto the follower. Hold it, press space (its torque goes off). Recorded into the second
     dataset <place-name>: put the brick on the plate shown on screen (green and blue alternate, so both tasks
     "place the brick on the green plate" / "... blue plate" get the same number of demos), open the gripper,
     hold still: ends by itself (PlaceJudge), bell, kept at once. The window has a green / blue border during the hand-over and the
     place. Then back to 1.
  Discarded -> teleop on, fix the scene, space = reset.
Poses (poses.json): "start" = episode start (--start); "home" = the leader's folded rest pose (--home), where a
locked leader is parked on quit before its torque goes off. --pick-only releases the leader at the start pose.
Data: LeRobot v3 dataset, Studio camera names, 1280x720 like Studio's own recordings (importable into Studio).
Train-ready via prepare_dataset.py --src ~/vla-recordings/<name>. Close any Studio session first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_SIZE, STUDIO_CAMERA_MAP, TASK_PLACE_BLUE, TASK_PLACE_GREEN,  # noqa: E402
                    resize_frame)
from move_to_start import JOINTS, read_state  # noqa: E402
from run_policy import find_one, make_robot  # noqa: E402
import brick_heatmap  # noqa: E402
import brick_layout  # noqa: E402
import camera_check  # noqa: E402

SOUNDS = Path("/usr/share/sounds/freedesktop/stereo")


def beep(name: str = "bell") -> None:
    """Play a sound without blocking: bell = your turn (start), dialog-warning = time up."""
    try:
        subprocess.Popen(["pw-play", str(SOUNDS / f"{name}.oga")],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass

TASK_PICK = "pick up a brick"
LEADER_SERIAL = "5C93149332"
SHORT_TO_STUDIO = {v: k for k, v in STUDIO_CAMERA_MAP.items()}   # overhead -> "overhead camera " etc.
FPS = 30
STORE_SIZE = (1280, 720)   # same as Studio recordings
POSES = json.loads((Path(__file__).resolve().parent / "poses.json").read_text())
HOME = [POSES["home"][j] for j in JOINTS]
START = [POSES["start"][j] for j in JOINTS]
INSPECT = np.array([POSES["inspect"][j] for j in JOINTS])
ROLL_LO, ROLL_HI = POSES["inspect_roll_sweep"]
N_VIEWS = int(POSES.get("inspect_views", 12))
CROP_X, CROP_Y, CROP_S = POSES["inspection_crop_xywh_1280x720"][:3]
RAISE = 12.0          # shoulder_lift units: lift the brick clear of the table before gliding
GRIP_SQUEEZE = 5.0    # carry: command this much below where the gripper stopped on the brick
MAX_SPEED = 60.0      # normalized units per second for scripted glides
SAG_MAX = 8.0       # max per-joint over-command to cancel gravity sag at the inspect pose
KEY_GRACE_S = 1.0     # space/Enter ignored this long after an episode starts (a held or repeated GO key kept
                      # the first real place episode after 6 frames, 5 Dec 14:12)
KEEP_DELAY_S = 0.0    # after a judge GOOD: d / r within this time = bad, else kept (Peter: 0 = keep at once)
SIMPLE_KEYS = False   # --layout: d / Backspace / r all = redo this brick; KEEP_DELAY_S = --keep-delay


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

    def __init__(self, hold=(14.0, 26.0), lift_min=6.0, still_s=1.0, fps=FPS, still_tol=1.0):
        # still_tol: every joint's range over still_s must be below it. Recording keeps 1.0; the sort loop passes
        # hold=(6, 26), still_tol=2.0 (sort_cycle.PICK_HOLD / PICK_STILL_TOL, measured 6 Dec).
        self.hold, self.lift_min, self.n_still, self.still_tol = hold, lift_min, int(still_s * fps), still_tol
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
        still = len(self.hist) == self.n_still and np.ptp(recent, axis=0).max() < self.still_tol
        if still:
            return "GOOD: lifted and still", True
        return "lifted: hold still", False


class PlaceJudge:
    """Ends a place episode by itself: the arm moves away from the inspection pose, the gripper opens (brick
    released), then everything is still for `still_s`."""

    def __init__(self, move_min=10.0, open_at=27.0, still_s=1.0, still_tol=2.0, fps=FPS):
        self.move_min, self.open_at, self.n_still = move_min, open_at, int(still_s * fps)
        self.still_tol = still_tol   # max joint range over still_s (was 1.0: too strict for a hand on the leader)
        self.spread = float("nan")   # last joint range over the still window, for the log
        self.hist: list[np.ndarray] = []
        self.start = None
        self.moved = False

    def update(self, state: np.ndarray) -> tuple[str, bool]:
        if self.start is None:
            self.start = state[:5].copy()
        self.hist = (self.hist + [state])[-self.n_still:]
        if np.abs(state[:5] - self.start).max() > self.move_min:
            self.moved = True
        if not self.moved:
            return "move over the plate", False
        if state[5] < self.open_at:
            return "over the plate? open the gripper", False
        self.spread = float(np.ptp(np.stack(self.hist), axis=0).max())
        still = len(self.hist) == self.n_still and self.spread < self.still_tol
        if still:
            return "GOOD: released", True
        return "released: hold still", False


def to_dict(pose):
    return {f"{j}.pos": float(v) for j, v in zip(JOINTS, pose)}


def leader_pose(leader) -> np.ndarray:
    a = leader.get_action()
    return np.array([a[f"{j}.pos"] for j in JOINTS], dtype=float)


def reset(robot, leader, home: np.ndarray, seconds: float, show, release: bool = True):
    """Glide follower and leader together to `home` (the start pose); release the leader only if `release`
    (the start pose is not stable for the leader under gravity: it stays locked until Peter holds it)."""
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
    if release:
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
    b marks the brick as a defect (its place episode then goes to the blue plate)."""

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


def inspect(robot, show, out: Path, episode: int, grip_cmd: float, sweep: bool = False) -> tuple[np.ndarray, str]:
    """Raise, glide to INSPECT (the place start pose), check the arm got there, save the side-camera view.
    sweep=True: full wrist-roll sweep (N_VIEWS views), back to INSPECT. Default (Peter, 5 Dec 14:15): one view, no
    rotation. Returns the pose the follower now holds and the brick label (b while at the pose = defect)."""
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
    sc.wait(0.3, "to inspect")
    # Gravity sag (elbow ~5 under a brick, 5 Dec): command past the target by the measured error, once.
    sag = np.clip(INSPECT[:5] - read_state(robot)[:5], -SAG_MAX, SAG_MAX)
    sag[4] = 0.0   # wrist roll doesn't sag
    if np.abs(sag).max() > 1.5:
        insp[:5] = INSPECT[:5] + sag
        sc.glide(insp, "to inspect (sag fix)")
    ep_dir = out / f"ep_{episode:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    views = []
    rolls = np.linspace(ROLL_LO, ROLL_HI, N_VIEWS) if sweep else [insp[4]]
    for v, roll in enumerate(rolls):
        tgt = insp.copy()
        tgt[4] = roll
        sc.glide(tgt, f"sweep {v + 1}/{len(rolls)}")
        sc.wait(0.35 if sweep else 0.8, f"view {v + 1}/{len(rolls)} (b = defect)")
        img = cv2.cvtColor(sc.obs["side"], cv2.COLOR_RGB2BGR)
        name = f"view_{v:02d}"
        cv2.imwrite(str(ep_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(ep_dir / f"{name}_crop.png"), img[CROP_Y:CROP_Y + CROP_S, CROP_X:CROP_X + CROP_S])
        views.append({"file": f"{name}.jpg", "roll": round(float(read_state(robot)[4]), 1),
                      "brick": find_brick(img, 913.0)})
    if sweep:
        sc.glide(insp, "back to inspect pose")
    err = np.abs(read_state(robot)[:5] - INSPECT[:5])
    (ep_dir / "meta.json").write_text(json.dumps(
        {"pick_episode": episode, "label": sc.label, "t": time.time(), "crop_xywh": [CROP_X, CROP_Y, CROP_S],
         "views": views}, indent=1))
    in_crop = sum(1 for v in views if v["brick"] and v["brick"]["in_crop"])
    seen = sum(1 for v in views if v["brick"])
    print(f"inspected pick ep {episode}: {len(views)} view(s), brick seen in {seen}, in the crop in {in_crop}; "
          f"pose error max {err.max():.1f} ({JOINTS[int(err.argmax())]}); label {sc.label} -> {ep_dir}", flush=True)
    if err.max() > 4.0:
        print(f"WARNING: follower {err.max():.1f} off the inspect pose at {JOINTS[int(err.argmax())]}", flush=True)
    if not in_crop:   # a brick lying on a plate is "seen" too: only one in the crop is in the gripper
        print("WARNING: no brick in the inspection crop: empty gripper / dropped? (d = discard the place)", flush=True)
    return sc.cmd.copy(), sc.label


def hand_over(robot, leader, pose: np.ndarray, show, seconds: float = 3.0) -> bool:
    """Glide the locked leader onto the follower's pose, then wait until Peter holds it and presses space;
    only then release its torque (released in the air, it would fall). False if q was pressed."""
    start = leader_pose(leader)
    n = int(seconds * FPS)
    for i in range(1, n + 1):
        u = i / n
        u = 3 * u**2 - 2 * u**3
        leader.bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(JOINTS, start + (pose - start) * u)})
        robot.send_action(to_dict(pose))
        show("leader moving to the arm - hands off", robot.get_observation())
        time.sleep(1 / FPS)
    print("hold the leader, then space = release it and start the place episode", flush=True)
    beep()
    while True:
        tick = time.perf_counter()
        robot.send_action(to_dict(pose))
        k = show("HOLD THE LEADER, then space", robot.get_observation())
        if k in (ord(" "), 13):
            break
        if k == ord("q"):
            return False
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
    leader.bus.disable_torque()
    return True


def record_episode(robot, leader, ds, task: str, judge, show, max_seconds: float, label: str):
    """Teleop and record one episode into ds until the judge, a key, or the time limit ends it.
    Returns (decision, last leader action, frames, Hz); decision is keep / discard / quit."""
    print(f"GO: {label} episode {ds.num_episodes} ({task})", flush=True)
    t0 = time.perf_counter()
    n, t_rec, decision, act = 0, 1e-3, None, None
    while decision is None:
        tick = time.perf_counter()
        act = leader_pose(leader)
        robot.send_action(to_dict(act))
        obs = robot.get_observation()
        state = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)
        frame = {"observation.state": state, "action": act.astype(np.float32), "task": task}
        for short, studio in SHORT_TO_STUDIO.items():
            frame[f"observation.images.{studio}"] = resize_frame(obs[short], STORE_SIZE)
        ds.add_frame(frame)
        n += 1
        el = time.perf_counter() - t0
        verdict, good = judge.update(state)
        if isinstance(judge, PlaceJudge) and n % FPS == 0:   # ~1/s: why a place does (not) end by itself
            print(f"  place {el:4.1f}s: gripper {state[5]:.0f} (open >= {judge.open_at:.0f}), "
                  f"moved {'yes' if judge.moved else 'no'}, still spread {judge.spread:.1f} "
                  f"(< {judge.still_tol:.0f} for 1 s) -> {verdict}", flush=True)
        k = show(f"REC {label} {el:4.1f}s  {verdict}   " + ("(k=keep d=redo)" if SIMPLE_KEYS else
                                                                  "(k=keep d=discard r=restart)"), obs)
        if good:   # judge says done: stop recording, keep after KEEP_DELAY_S unless Peter says bad (d / r)
            print(f"auto: GOOD {label}: keeping in {KEEP_DELAY_S:.0f} s unless d / r", flush=True)
            beep()
            t_done = time.perf_counter()
            while decision is None:
                left = KEEP_DELAY_S - (time.perf_counter() - t_done)
                k = show(f"DONE {label}: keep in {max(left, 0):.1f}s   " + ("d=REDO  k=keep now" if SIMPLE_KEYS else
                                                                           "d=discard  r=restart  k=keep now"), obs)
                decision = {ord("k"): "keep", 13: "keep", ord("d"): "discard", 8: "discard",
                            ord("r"): "restart", ord("q"): "quit"}.get(k)
                if decision is None and left <= 0:
                    decision = "keep"
        elif k == ord("k") and el > KEY_GRACE_S:   # k, not space: a held/repeated GO space kept empty episodes
            decision = "keep"
        elif k in (ord("d"), 8):
            decision = "discard"
        elif k == ord("r"):
            decision = "restart"
        elif k == ord("q"):
            decision = "quit"
        elif el > max_seconds:
            print("max time: keep (k) or discard (d)?", flush=True)
            beep("dialog-warning")
            while decision is None:
                k = show("TIME UP  k=keep  d=discard  r=restart  q=quit", obs)
                decision = {ord("k"): "keep", ord("d"): "discard", 8: "discard", ord("r"): "restart",
                            ord("q"): "quit"}.get(k)
        if decision is None:
            t_rec = time.perf_counter() - t0
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
    return decision, act, n, n / max(t_rec, 1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="pick")
    ap.add_argument("--place-name", default="place")
    ap.add_argument("--root", default=str(Path.home() / "vla-recordings"))
    ap.add_argument("--home", default=",".join(f"{v:g}" for v in HOME),
                    help="park pose (folded rest) for the leader before its torque goes off, 6 normalized values")
    ap.add_argument("--start", default=",".join(f"{v:g}" for v in START),
                    help="start pose of every pick episode (wrist camera looking down), 6 normalized values "
                         "(pan,lift,elbow,wflex,roll,gripper)")
    ap.add_argument("--reset-seconds", type=float, default=3.0)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument("--sweep", action="store_true",
                    help="full wrist-roll sweep at the inspect pose (12 views); default: one view, no rotation")
    ap.add_argument("--skip-camera-check", action="store_true",
                    help="don't run camera_check.py at startup (the per-GO check still warns)")
    ap.add_argument("--layout", action="store_true",
                    help="with --pick-only: wait at the start pose with a random multi-brick layout drawn live on the "
                         "overhead view (brick_layout.py); pick the numbered brick (closest to the robot base), "
                         "space = GO; new layout when all are picked")
    ap.add_argument("--keep-delay", type=float, default=3.0,
                    help="with --layout: seconds after an automatic DONE in which d = redo (then kept)")
    ap.add_argument("--pick-only", action="store_true",
                    help="old loop: no inspect/place, put the brick back by teleop after each episode")
    args = ap.parse_args()
    global KEEP_DELAY_S, SIMPLE_KEYS
    if args.layout:
        KEEP_DELAY_S, SIMPLE_KEYS = args.keep_delay, True

    from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    # Camera check before anything moves or any dataset is touched (cameras are released again after).
    if not args.skip_camera_check and not camera_check.run(quiet=True, crop=False):
        sys.exit("camera check FAILED: fix the cameras (or re-save the reference: "
                 "camera_check.py --save-reference), or run with --skip-camera-check")
    cam_ref = camera_check.load_reference()

    home = np.array([float(v) for v in args.home.split(",")])
    assert home.shape == (6,), "--home needs 6 values"
    start = np.array([float(v) for v in args.start.split(",")])
    assert start.shape == (6,), "--start needs 6 values"
    root = Path(args.root).expanduser()
    # brick start positions of the kept picks: drive the "next best spot" hint on the overhead view
    pos_file = root / f"{args.name}_positions.json"
    positions = json.loads(pos_file.read_text()) if pos_file.exists() else None
    layout_rng = np.random.default_rng()
    info = root / args.name / "meta" / "info.json"
    n_eps = json.loads(info.read_text()).get("total_episodes", 0) if info.exists() else 0
    if positions is None or len(positions) != n_eps:
        print(f"finding the brick start position of {n_eps} pick episodes (coverage hint)...", flush=True)
        positions = brick_heatmap.dataset_positions(root / args.name) if n_eps else []
        pos_file.parent.mkdir(parents=True, exist_ok=True)
        pos_file.write_text(json.dumps(positions))
    last_cell = None
    ds = open_dataset(root / args.name, STORE_SIZE)
    ds_place = None if args.pick_only else open_dataset(root / args.place_name, STORE_SIZE)
    insp_out = root / f"{args.name}_inspect"

    robot = make_robot(("overhead", "wrist", "side"), None, max_rel=25.0, release_torque=False)
    leader = make_teleoperator_from_config(SOLeaderTeleopConfig(
        port=find_one(f"/dev/serial/by-id/*{LEADER_SERIAL}*", "leader arm"), id="leader", use_degrees=False))
    robot.connect()
    leader.connect()

    cv2.namedWindow("record", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("record", 560, 1010)   # cameras stacked vertically: overhead, wrist, side

    ui = {"plate": None, "target": None, "cnt": None, "brick": None, "layout": None, "li": 0}   # "green"/"blue" while a place is handed over / recorded: coloured border

    def show(status, obs):
        if obs is not None:
            tiles = [cv2.cvtColor(resize_frame(obs[c]), cv2.COLOR_RGB2BGR) for c in ("overhead", "wrist", "side")]
            if ui["layout"] is not None:
                brick_layout.draw_live(tiles[0], DEFAULT_SIZE[0] / STORE_SIZE[0], ui["layout"], ui["li"])
            if ui["target"] is not None:
                brick_heatmap.draw_target(tiles[0], DEFAULT_SIZE[0] / STORE_SIZE[0], ui["target"], ui["cnt"],
                                          ui["brick"])
            img = np.vstack(tiles)
        else:
            img = np.zeros((DEFAULT_SIZE[1] * 3, DEFAULT_SIZE[0], 3), np.uint8)
        bar = np.zeros((70, img.shape[1], 3), np.uint8)
        counts = f"pick {ds.num_episodes}" + (f"  place {ds_place.num_episodes}" if ds_place else "")
        cv2.putText(bar, counts, (12, 28), 0, 0.9, (0, 255, 255), 2)
        cv2.putText(bar, status, (12, 60), 0, 0.75, (0, 255, 255), 2)
        img = np.vstack([bar, img])
        if ui["plate"]:
            col = (60, 200, 0) if ui["plate"] == "green" else (230, 160, 0)   # BGR
            img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=col)
            cv2.putText(img, f"PLACE ON {ui['plate'].upper()}", (50, 32), 0, 1.0, (255, 255, 255), 3)
        cv2.imshow("record", img)
        return cv2.waitKey(1) & 0xFF

    def not_recorded(msg):
        """Teleop without recording (fix the scene); space = go on, q = quit. Returns False on q."""
        print(f"{msg}, then space", flush=True)
        beep()
        while True:
            tick = time.perf_counter()
            robot.send_action(to_dict(leader_pose(leader)))
            k = show(f"NOT REC: {msg}, space", robot.get_observation())
            if k in (ord(" "), 13):
                return True
            if k == ord("q"):
                return False
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))

    leader_locked = False
    try:
        while True:
            reset(robot, leader, start, args.reset_seconds, show, release=args.pick_only and not args.layout)
            leader_locked = not args.pick_only or args.layout   # locked at the start pose until GO
            if not args.pick_only or args.layout:
                print("put a brick on the table, then HOLD THE LEADER and space = GO (releases it)", flush=True)
                beep()
                if args.layout:
                    if ui["layout"] is None or ui["li"] >= len(ui["layout"]):
                        ui["layout"], ui["li"] = brick_layout.next_layout(layout_rng), 0
                        print(f"NEW LAYOUT: {len(ui['layout'])} bricks, cells "
                              f"{[b['cell'] for b in ui['layout']]} - place them as drawn", flush=True)
                    print(f"pick brick {ui['li'] + 1} of {len(ui['layout'])} (closest to the base)", flush=True)
                    status = (f"WAIT: bricks as drawn, pick #{ui['li'] + 1} of {len(ui['layout'])}, "
                              f"hold leader, space=GO")
                else:
                    (tr, tc), rot, cnt = brick_heatmap.next_target(positions, last_cell)
                    ui["target"], ui["cnt"], ui["brick"] = ((tr, tc), rot), cnt, None
                    print(f"next best spot: row {tr + 1} (1 = far), column {tc + 1} (1 = plate side), "
                          f"rotate {rot} deg", flush=True)
                    status = f"WAIT: brick in GREEN box, {rot} deg, hold leader, space=GO"
                k, prev, frozen = None, {}, {}
                n_wait = 0
                while True:
                    tick = time.perf_counter()
                    obs = robot.get_observation()
                    if n_wait % 5 == 0:   # live brick position on the overhead view
                        ui["brick"] = brick_heatmap.find_brick(cv2.cvtColor(obs["overhead"], cv2.COLOR_RGB2BGR))
                    n_wait += 1
                    for c in camera_check.CAMS:   # same frame over and over = stalled camera
                        small = obs[c][::16, ::16]
                        frozen[c] = frozen.get(c, 0) + 1 if c in prev and np.array_equal(small, prev[c]) else 0
                        prev[c] = small
                    k = show(status, obs)
                    time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - tick)))
                    if k == ord("q"):
                        break
                    if k == ord("g"):          # go anyway after a failed camera check
                        print("GO despite the camera check (g)", flush=True)
                        break
                    if k in (ord(" "), 13):    # camera check on the current frames before each new episode
                        rows = camera_check.check_frames(obs, cam_ref, crop=False)
                        rows += [(c, "FAIL", "frozen (same frame 0.5 s)") for c, n in frozen.items() if n >= 15]
                        bad = [r for r in rows if r[1] == "FAIL"]
                        for who, lvl, msg in rows:
                            if lvl != "PASS":
                                print(f"  camera {lvl} {who}: {msg}", flush=True)
                        if not bad:
                            break
                        status = f"CAM FAIL {bad[0][0]}: fix, space / g=go anyway"
                        print("camera check FAILED: fix it and press space again, or g = go anyway", flush=True)
                if k == ord("q"):
                    break
                leader.bus.disable_torque()   # Peter holds it: free for teleop
                leader_locked = False
                go_brick = brick_heatmap.find_brick(cv2.cvtColor(obs["overhead"], cv2.COLOR_RGB2BGR))
                ui["target"] = None

            # 1) pick (recorded)
            decision, act, n, rate = record_episode(robot, leader, ds, TASK_PICK, PickJudge(), show,
                                                    args.max_seconds, "pick")
            if args.layout and decision == "restart":
                decision = "discard"   # one key: redo this brick (put it back first, then the same brick again)
            if decision == "keep":
                if not args.pick_only:
                    lock_leader(leader)   # Peter can let go; the leader holds its pose
                    leader_locked = True
                ds.save_episode()
                print(f"kept pick episode {ds.num_episodes - 1}: {n} frames, {rate:.1f} Hz", flush=True)
                if args.layout:
                    brick_layout.log_episode(root / f"{args.name}_layouts.jsonl", ds.num_episodes - 1,
                                             ui["layout"], ui["li"])
                    ui["li"] += 1
                if not args.pick_only:
                    positions.append(go_brick)
                    pos_file.write_text(json.dumps(positions))
                    last_cell = brick_heatmap.cell_of(go_brick)
            else:
                ds.clear_episode_buffer()
                print(f"discarded pick ({n} frames, {rate:.1f} Hz)", flush=True)
            if decision == "quit":
                break
            if decision == "restart":
                print("restart pick: put the brick back; arms go to the start pose", flush=True)
                continue
            if decision != "keep" or args.pick_only:
                msg = ("fix the scene" if not args.pick_only else "brick back, open gripper" if not args.layout
                       else "brick away, open gripper" if decision == "keep"
                       else "REDO: brick back in its outline, open gripper")
                if not not_recorded(msg):
                    break
                continue

            # 2) inspect (scripted, not recorded)
            try:
                pose, label = inspect(robot, show, insp_out, ds.num_episodes - 1, float(act[5]), args.sweep)
            except Abort:
                print("stopped during the inspection: follower holds where it is", flush=True)
                break

            # 3) place (recorded): plates alternate so both tasks get the same number of demos; defect -> blue
            plate = "blue" if label == "defect" or ds_place.num_episodes % 2 else "green"
            task = TASK_PLACE_BLUE if plate == "blue" else TASK_PLACE_GREEN
            print(f"next: place on the {plate.upper()} plate", flush=True)
            ui["plate"] = plate
            handed = True
            while True:
                if not hand_over(robot, leader, pose, show):
                    handed = False   # q at the hand-over: nothing recorded
                    break
                leader_locked = False
                decision, act, n, rate = record_episode(robot, leader, ds_place, task, PlaceJudge(), show,
                                                        args.max_seconds, f"place {plate.upper()}")
                if decision != "restart":
                    break
                # r: drop this take, follower glides back (brick still in the gripper) and the place starts over
                ds_place.clear_episode_buffer()
                print(f"restart place ({n} frames dropped): follower back to the start of the place", flush=True)
                lock_leader(leader)
                leader_locked = True
                try:
                    Script(robot, show).glide(pose, "back to the start of the place")
                except Abort:
                    handed = False
                    break
            ui["plate"] = None
            if not handed:
                break
            if decision == "keep":
                lock_leader(leader)
                leader_locked = True
                ds_place.save_episode()
                print(f"kept place episode {ds_place.num_episodes - 1} ({plate}): {n} frames, {rate:.1f} Hz",
                      flush=True)
            else:
                ds_place.clear_episode_buffer()
                print(f"discarded place ({n} frames, {rate:.1f} Hz)", flush=True)
                if decision == "quit" or not not_recorded("fix the scene"):
                    break
    finally:
        ds.finalize()
        if ds_place is not None:
            ds_place.finalize()
        if leader_locked:
            print("parking the leader at home before its torque goes off", flush=True)
            park_leader(leader, home)
        leader.disconnect()
        robot.disconnect()   # follower torque stays on
        cv2.destroyAllWindows()
        print(f"{ds.num_episodes} pick episodes in {ds.root}"
              + (f", {ds_place.num_episodes} place episodes in {ds_place.root}" if ds_place else ""), flush=True)


if __name__ == "__main__":
    main()
