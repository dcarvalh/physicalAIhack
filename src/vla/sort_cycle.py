"""The whole sort cycle on the SO-101: pick (model) -> inspect (script + PatchCore) -> place (model), repeat.

One process opens the follower and the cameras once and keeps both models loaded. This is option B of
docs/how-we-worked/notes/control-loop-plan.html (LeRobot follower + physicalai InferenceModel); Studio is not used at run time.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  PYTHONPATH=src $PY -I src/vla/sort_cycle.py --dry-run                        # check settings, no hardware
  PYTHONPATH=src $PY -I src/vla/sort_cycle.py --hand-pick --bricks 3           # no pick model: hand the brick in
  PYTHONPATH=src $PY -I src/vla/sort_cycle.py --pick-model <export dir> --bricks 5

One cycle (dashboard states in capitals, see docs/interfaces.md):
  PRESENT  glide to `start` (poses.json), run the pick model ("pick up a brick") until PickJudge (record_pick.py)
           says the brick is held, lifted and still. Timeout -> back to `start`, try again.
  FREEZE   raise, glide to `inspect`, cancel the gravity sag (as record_pick.inspect).
  INSPECT  turn wrist_roll through --views angles over inspect_roll_sweep. At each: crop the side D415 frame with the
           poses.json box and score it with PatchCore (vision.inspector.Inspector, device from vision.toml; the score
           is the anomaly map's max ON THE BRICK, [decision] score = "brick", so the gripper doesn't count).
           Verdict: --min-bad-views (default 1) defective views -> defect, else any uncertain ->
           [decision] uncertain_route, else good. The full side frame of every view is saved for retraining.
           No drop check after inspection by default (Peter, 6 Dec): a pick that ended "lifted" (gripper stopped
           in the holding range) goes on to place, EXCEPT with --detector v5 when v5 finds no brick in any view:
           that try is an "empty pick" and the loop picks again (run 1206-1327: a false "lifted" was placed on
           green). --drop-check brings back the old rule: no brick in the crop in any view = dropped -> back to PRESENT (too strict: off-centre bricks poke out of the fixed box).
  UNROTATE wrist back, settle onto the place demos' start pose from below (as settle_place_start.py).
  PLACE    place model with "place the brick on the green plate" (good) or "... blue plate" (defect),
           until PlaceJudge says released and still.
  RETURN   raise, back to `start`.
Stop: Ctrl+C once, `touch src/vla/STOP` or `./sort --stop`: the gripper opens where the arm is (the brick drops), the
arm raises and glides slowly to the pick start pose ("home" in the messages), torque on. The same glide home ends a finished
batch (without the drop). E-STOP: Ctrl+C twice, `touch src/vla/ESTOP` or `./sort --estop`: the arm freezes where it
is (measured position commanded), torque on. Ctrl+C a third time quits at once. Both are checked every 30 Hz tick.
Before: close Studio (it holds the arm and the cameras). At start the loop raises the arm, glides to the pick start
pose, runs src/vla/lock_cameras.sh there (overhead + wrist; the side D415 keeps the PatchCore lock) and waits 1 s, then begins (go_start).
The side D415 gets the same lock as the PatchCore photos: data/camera_lock.json if it exists, else
vision.collect_sweep.PICK_LOCK (the same rule collect_sweep.py uses).
Logs: runs/sort/<time>/cycles.jsonl, heatmap per view (green = brick mask), full side frames in frames/
(the same 1280x720 format as data/raw/good, so they can go into a PatchCore retrain); dashboard events
(src/dashboard/emit.py); inspector decisions in runs/inspect/decisions.jsonl. Live dashboard (python
src/dashboard/server.py, sort_master starts it): states, arm joints, and the overhead camera with the
wrist inset 4x a second from its own thread (emit.CameraFeed; --live-cam none turns it off). During INSPECT the
panel shows the PatchCore heatmap per view instead.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # src/vla modules
sys.path.insert(0, str(HERE.parent))   # src: vision, dashboard

from common import STUDIO_CAMERA_MAP, TASK_PLACE_BLUE, TASK_PLACE_GREEN  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIFT, ELBOW, ROLL, GRIP = 1, 2, 4, 5
POSES = json.loads((HERE / "poses.json").read_text())
START = np.array([POSES["start"][j] for j in JOINTS], float)
INSPECT = np.array([POSES["inspect"][j] for j in JOINTS], float)
ROLL_LO, ROLL_HI = POSES["inspect_roll_sweep"]
CROP_BOX = POSES["inspection_crop_xywh_1280x720"]        # x, y, w, h in the 1280x720 side frame
# Median first state of the place demos (docs/how-we-worked/notes/PLACE_RUN_HANDOFF.md); settle_place_start.py uses the same.
PLACE_START = np.array([-23.6, -8.3, -3.7, 66.1, -53.0, 17.2])
PLACE_MODEL = "~/.local/share/physicalai/models/cee317ce-d36e-421a-84d5-c0b5e4ab2abb/exports/openvino"
TASK_PICK = "pick up a brick"          # as record_pick.py recorded the pick demos
SIDE_SERIAL = "243722061698"           # inspection (side) D415
SHORT_TO_STUDIO = {v: k for k, v in STUDIO_CAMERA_MAP.items()}   # overhead -> "overhead camera " etc.
STOP_FILE = HERE / "STOP"     # touch it (or ./sort --stop, or Ctrl+C once): drop the brick, go home
ESTOP_FILE = HERE / "ESTOP"   # touch it (or ./sort --estop, or Ctrl+C twice): freeze where it is, now
# Where a stop or a finished batch parks the arm: the pick START pose, not poses.json "home" (folded, wrist camera
# at the ceiling), so the next run's camera exposure lock sees the table (Peter, 6 Dec).
HOME = START.copy()
OV_CACHE = Path.home() / ".cache" / "sort_ov"   # compiled policy blobs (outside git), see Policy
FPS = 30
SPEED = 40.0        # scripted glides, normalized units per second
RAISE = 12.0        # shoulder_lift units: lift clear of the table / plate before gliding
GRIP_SQUEEZE = 5.0  # carry: command this much below where the gripper stopped on the brick (as record_pick)
SAG_MAX = 8.0       # max over-command to cancel gravity sag
GRIP_HOLD = 17.2    # gripper command while holding (place demos start here)
GRIP_OPEN = 50.0    # hand-pick: open wide
# Pick judge for the sort loop (Peter, 6 Dec, measured on the arm): the gripper settles 0.6 above its command when
# empty (commands 0.2-4.8 seen -> empty reads <= ~5.4), at 8.2 on a thin / side-held brick, 17 on a 2x2 held flat.
# Holding = settled above 6 (up to 26; above 28 = open). Still = every joint within 2 units over 1 s (was 1 unit:
# up to 3.7 s lost to small corrections after the lift). Recording (record_pick.py) keeps its own defaults.
PICK_HOLD = (6.0, 26.0)
PICK_STILL_TOL = 2.0


class Stop(Exception):
    """Stop the loop: drop the brick where the arm is, raise, glide home (go_home)."""


class EStop(Exception):
    """Emergency stop: hold the measured position right now (freeze), torque stays on."""


STOP_LEVEL = [0]          # Ctrl+C count: 1 = Stop (go home), 2 = EStop (freeze), 3 = quit the process at once
WAITING_INPUT = [False]   # --hand-pick prompt is blocking in input(): Ctrl+C must interrupt it


def on_sigint(signum, frame) -> None:
    """Ctrl+C only sets a flag; Arm.send acts on it at the next 30 Hz tick, so a serial write is never cut."""
    STOP_LEVEL[0] += 1
    if STOP_LEVEL[0] == 1:
        print("\nCtrl+C: STOP -> drop the brick here and go home.  (Ctrl+C again = FREEZE now)", flush=True)
    elif STOP_LEVEL[0] == 2:
        print("\nCtrl+C again: E-STOP -> freeze now.  (Ctrl+C again = quit at once, the arm keeps its last command)",
              flush=True)
    else:
        os._exit(130)
    if WAITING_INPUT[0]:
        raise KeyboardInterrupt


def check_stop(homing: bool = False) -> None:
    if STOP_LEVEL[0] >= 2 or ESTOP_FILE.exists():
        raise EStop("Ctrl+C twice" if STOP_LEVEL[0] >= 2 else f"{ESTOP_FILE} exists")
    if not homing and (STOP_LEVEL[0] >= 1 or STOP_FILE.exists()):
        raise Stop("Ctrl+C" if STOP_LEVEL[0] >= 1 else f"{STOP_FILE} exists")


FEED = None   # dashboard.emit.CameraFeed while the robot is connected


def live_cam(on: bool) -> None:
    """Pause the live camera panel while inspect() shows heatmaps there, resume after."""
    if FEED is not None:
        FEED.resume() if on else FEED.pause()


def emit(kind: str, *args, **kw) -> None:
    """Dashboard events (docs/interfaces.md). Never let the dashboard stop the arm."""
    try:
        from dashboard import emit as dash
        getattr(dash, kind)(*args, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"(dashboard {kind}: {e})", flush=True)


class Arm:
    """Follower commands at 30 Hz. Every command checks for a stop (Ctrl+C, STOP / ESTOP file)."""

    def __init__(self, robot):
        self.robot = robot
        self.homing = False   # go_home is running: only an E-STOP may interrupt it
        self.obs = robot.get_observation()
        self.cmd = self.state()

    def state(self, fresh: bool = True) -> np.ndarray:
        if fresh:
            self.obs = self.robot.get_observation()
        q = np.array([self.obs[f"{j}.pos"] for j in JOINTS], dtype=float)
        if fresh:
            emit("joints", dict(zip(JOINTS, q.tolist())))  # runs/dashboard/joints.json (throttled to 10 Hz)
        return q

    def send(self, pose) -> None:
        check_stop(self.homing)
        self.cmd = np.asarray(pose, float).copy()
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, self.cmd)})

    def glide(self, target, speed: float = SPEED, min_s: float = 0.6) -> None:
        start, target = self.cmd.copy(), np.asarray(target, float)
        n = max(1, int(max(min_s, float(np.abs(target - start).max()) / speed) * FPS))
        for i in range(1, n + 1):
            t = time.perf_counter()
            u = i / n
            self.send(start + (target - start) * (3 * u**2 - 2 * u**3))
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t)))

    def hold(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            t = time.perf_counter()
            self.send(self.cmd)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t)))

    def sag_fixed(self, target: np.ndarray) -> np.ndarray:
        """Gravity holds the arm below `target` under a brick: command past it by the error, once."""
        self.hold(0.3)
        sag = np.clip(target - self.state(), -SAG_MAX, SAG_MAX)
        sag[ROLL] = sag[GRIP] = 0.0
        cmd = target + sag
        if np.abs(sag).max() > 1.5:
            self.glide(cmd)
        return cmd

    def settle(self, target: np.ndarray, tol: float = 1.5) -> float:
        """Approach shoulder_lift and elbow from below (from above they stop ~5 short), as settle_place_start.py."""
        err = np.inf
        for attempt in range(3):
            via = target.copy()
            via[LIFT] -= 6 + 3 * attempt
            via[ELBOW] -= 6 + 3 * attempt
            self.glide(via, speed=12.0, min_s=2.0)
            self.hold(0.3)
            self.glide(target, min_s=1.5)
            self.hold(0.8)
            err = float(np.abs(self.state() - target)[:5].max())
            if err <= tol:
                break
        return err


def go_home(arm: Arm, why: str, drop: bool = True) -> None:
    """Stop: open the gripper where the arm is (the brick drops there), raise, glide slowly to the start pose (HOME).
    Only an E-STOP (Ctrl+C again / ESTOP file) interrupts it. Torque stays on at home."""
    arm.homing = True
    print(f"\nSTOP ({why}): {'dropping the brick here, ' if drop else ''}going home", flush=True)
    emit("state", "HOMING", note=why)
    arm.cmd = arm.state()          # start from where the arm really is (a model may have been mid-chunk)
    pose = arm.cmd.copy()
    if drop:
        pose[GRIP] = GRIP_OPEN
        arm.glide(pose, min_s=0.8)
        arm.hold(0.5)
    pose[LIFT] = max(-100.0, pose[LIFT] - RAISE)   # lift clear of the table / plate first
    arm.glide(pose, speed=SPEED / 2, min_s=1.0)
    arm.glide(HOME, speed=SPEED / 2, min_s=3.0)
    arm.hold(0.5)
    emit("state", "HOME", note=f"stopped: {why}")
    print("at home (torque on).", flush=True)


def go_start(arm: Arm, lock: bool = True) -> None:
    """Run start: raise, glide slowly to the pick START pose, lock the cameras there (lock_cameras.sh), let the wrist
    camera's auto white balance settle on the table view, then the cycle begins. Stoppable like any move."""
    print("\nmoving to the start pose before the first cycle ...", flush=True)
    emit("state", "HOME", note="moving to the start pose")
    arm.cmd = arm.state()
    up = arm.cmd.copy()
    up[LIFT] = max(-100.0, up[LIFT] - RAISE)
    arm.glide(up, speed=SPEED / 2, min_s=1.0)
    arm.glide(START, speed=SPEED / 2, min_s=3.0)
    arm.hold(0.5)
    if lock:
        print("== locking cameras at the start pose (src/vla/lock_cameras.sh)", flush=True)
        # overhead + wrist only: SideCamera() already gave the side D415 the PatchCore photo lock
        subprocess.call(["bash", str(HERE / "lock_cameras.sh")], env={**os.environ, "SKIP_INSPECT": "1"})
    arm.hold(1.0)   # wrist white balance stays auto: let it settle on the table, not on whatever it saw before
    print("at the start pose: starting the cycle.", flush=True)


def freeze(arm: Arm, why: str) -> None:
    """E-STOP: command the measured position, so the arm stops where it is now (no STOP checks here)."""
    try:
        q = arm.state()
        arm.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, q)})
    finally:
        print(f"\nE-STOP ({why}): frozen where it is, torque on.", flush=True)
        emit("state", "ESTOP", note=why)


class Policy:
    """A Studio export (exports/openvino), as check_studio_export.py and the place run use it."""

    def __init__(self, path: str, device: str, cams: list[str]):
        from physicalai.inference import InferenceModel
        t = time.time()
        # OpenVINO model cache: the first run compiles for the device and saves the blob, later runs load it
        # (Pi0.5 on the iGPU: ~18 s cold, docs/efficiency/pi05/COMPILE_PI05.md). Keyed per model + driver.
        OV_CACHE.mkdir(parents=True, exist_ok=True)
        self.model = InferenceModel(str(Path(path).expanduser()), backend="openvino", device=device,
                                    CACHE_DIR=str(OV_CACHE))
        print(f"loaded {path} on {device} in {time.time() - t:.1f} s (cache {OV_CACHE}); cameras {cams}", flush=True)
        self.cams = cams   # short names: each model gets only its own cameras

    def chunk(self, obs: dict, task: str) -> tuple[np.ndarray, float]:
        x = {"state": np.array([[obs[f"{j}.pos"] for j in JOINTS]], np.float32), "task": [task]}
        for c in self.cams:
            x[f"images.{SHORT_TO_STUDIO[c]}"] = np.asarray(obs[c], dtype=np.uint8)[None]
        t = time.perf_counter()
        a = np.asarray(self.model.predict_action_chunk(x), dtype=float).reshape(-1, len(JOINTS))
        return a, (time.perf_counter() - t) * 1e3


class EventEnd:
    """--end-on-event: wraps PickJudge/PlaceJudge and ends the phase once the judge has reported the event
    ("lifted: ..." / "released: ...") for `ticks` ticks in a row, without waiting for its 1 s of stillness.
    The model keeps the arm moving a little after the lift/release, so the stillness rule timed out after the job
    was already done (SORT_PLAN priority 3). Stillness still ends the phase if it comes first."""

    def __init__(self, judge, prefix: str, ticks: int):
        self.judge, self.prefix, self.ticks, self.n = judge, prefix, max(1, ticks), 0

    def update(self, state: np.ndarray) -> tuple[str, bool]:
        status, done = self.judge.update(state)
        self.n = self.n + 1 if status.startswith(self.prefix) else 0
        if not done and self.n >= self.ticks:
            return f"{status} -> ended on event after {self.n} ticks", True
        return status, done


def judged(judge, prefix: str, args):
    return EventEnd(judge, prefix, round(args.event_s * FPS)) if args.end_on_event else judge


def run_model(arm: Arm, pol: Policy, task: str, judge, timeout_s: float, exec_steps: int,
              async_lead: int = 0, ticks_csv: Path | None = None) -> tuple[bool, dict]:
    """Predict a chunk, run its first exec_steps actions at 30 Hz, repeat until the judge says done or timeout.

    async_lead > 0 (--async-chunks): async_lead ticks before the current chunk runs out, start the next prediction on a
    worker thread from the observation of that tick, keep moving, then skip the first async_lead actions of the new
    chunk (the arm already covered that time). The arm no longer stands still while the iGPU predicts.
    stall_ms = how long the arm waited for each new chunk after the first (sync: the whole prediction).
    ticks_csv: every tick's measured joints, commanded joints and judge status go there (written even on a stop),
    to measure how much the arm jitters after a lift (pick judge rules, 6 Dec)."""
    pol.model.reset()
    t0, lat, stalls, late = time.perf_counter(), [], [], 0
    q = arm.state()
    status, _ = judge.update(q)   # the judge's start = the pose before the first action
    ticks = [(0.0, status, q, arm.cmd.copy())]
    timeline = [[0.0, status]]    # judge status changes: [s, status]
    acts, ms = pol.chunk(arm.obs, task)
    lat.append(ms)
    pool = ThreadPoolExecutor(1, thread_name_prefix="policy") if async_lead > 0 else None
    try:
        while True:
            steps, nxt = acts[:exec_steps], None
            for i, a in enumerate(steps):
                t = time.perf_counter()
                arm.send(a)
                q = arm.state()
                status, done = judge.update(q)
                ticks.append((t - t0, status, q, arm.cmd.copy()))
                if status != timeline[-1][1]:
                    timeline.append([round(t - t0, 2), status])
                if done or t - t0 > timeout_s:
                    info = {"task": task, "s": round(t - t0, 2), "chunks": len(lat), "status": status,
                            "gripper_end": round(float(q[GRIP]), 2), "timeline": timeline,
                            "policy_ms": round(float(np.mean(lat)), 1),
                            "stall_ms": round(float(np.mean(stalls)), 1) if stalls else None,
                            "late_ticks": late, "async_lead": async_lead}
                    print(f"  {task!r}: {'done' if done else 'TIMEOUT'} after {info['s']} s ({status}); "
                          f"{len(lat)} chunks, {info['policy_ms']} ms each, arm waited {info['stall_ms']} ms per chunk"
                          f"{' (async)' if pool else ''}, {late} late ticks", flush=True)
                    return done, info
                if pool and nxt is None and i >= len(steps) - 1 - async_lead:
                    nxt = pool.submit(pol.chunk, arm.obs, task)   # obs of this tick; the main thread owns the bus
                dt = time.perf_counter() - t
                late += dt > 1.5 / FPS
                time.sleep(max(0.0, 1 / FPS - dt))
            tw = time.perf_counter()
            if nxt is None:
                acts, ms = pol.chunk(arm.obs, task)
            else:
                acts, ms = nxt.result()
                acts = acts[min(async_lead, len(acts) - 1):]
            stalls.append((time.perf_counter() - tw) * 1e3)
            lat.append(ms)
    finally:
        if pool:
            pool.shutdown(wait=True)   # at most one prediction in flight
        if ticks_csv is not None:
            write_ticks(ticks_csv, ticks)


def write_ticks(path: Path, ticks: list) -> None:
    """One row per 30 Hz tick: time, judge status, measured joints (s_*), commanded joints (c_*)."""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "status", *[f"s_{j}" for j in JOINTS], *[f"c_{j}" for j in JOINTS]])
        for t, st, q, cmd in ticks:
            w.writerow([f"{t:.3f}", st, *[f"{v:.2f}" for v in q], *[f"{v:.2f}" for v in cmd]])


class SideCamera:
    """Inspection D415, opened and locked exactly as collect_sweep.py took the PatchCore photos."""

    def __init__(self):
        from vision import config as vconfig
        from vision.collect import LOCK_FILE, apply_lock, grab, open_realsense
        from vision.collect_sweep import PICK_LOCK

        self._grab = grab
        self.pipe, sensor, intr = open_realsense(SIDE_SERIAL, 1280, 720, 30)
        self.fx = float(intr[0])
        for _ in range(30):
            grab(self.pipe)
        lock_file = vconfig.path(LOCK_FILE)
        vals = json.loads(lock_file.read_text()) if lock_file.exists() else PICK_LOCK
        apply_lock(sensor, vals)
        try:
            import pyrealsense2 as rs
            sensor.set_option(rs.option.power_line_frequency, 1)   # 50 Hz, as collect_sweep / lock_cameras.sh
        except Exception as e:  # noqa: BLE001
            print("could not set power line frequency:", e)
        for _ in range(10):
            grab(self.pipe)
        print(f"side camera locked ({lock_file if lock_file.exists() else 'PICK_LOCK'}): {vals}", flush=True)

    def frame(self) -> np.ndarray:
        for _ in range(3):   # drop buffered frames
            rgb = self._grab(self.pipe)
        return rgb

    def close(self) -> None:
        self.pipe.stop()


def inspect(arm: Arm, side: SideCamera, inspector, views: int, out: Path, n: int, check_drop: bool,
            min_bad: int = 1, t: int = 0) -> dict:
    """FREEZE + INSPECT. Returns verdict info; 'dropped' if no view shows a brick in the crop."""
    import cv2
    from inspect_pose import find_brick
    from vision.crop import cut
    from vision.inspector import _log, overlay

    emit("state", "FREEZE", brick=n)
    grip = min(arm.cmd[GRIP], arm.state()[GRIP] - GRIP_SQUEEZE)
    up = arm.cmd.copy()
    up[LIFT] -= RAISE
    up[GRIP] = grip
    arm.glide(up)
    insp = INSPECT.copy()
    insp[GRIP] = grip
    arm.glide(insp, min_s=2.0)
    insp = arm.sag_fixed(insp)

    emit("state", "INSPECT", brick=n)
    live_cam(False)
    rolls = [insp[ROLL]] if views <= 1 else list(np.linspace(ROLL_LO, ROLL_HI, views))
    rank = {"good": 0, "uncertain": 1, "bad": 2}
    per_view, worst, in_crop = [], None, 0
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for k, roll in enumerate(rolls):
        tgt = insp.copy()
        tgt[ROLL] = roll
        arm.glide(tgt)
        arm.hold(0.35)
        rgb = side.frame()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(frames / f"{out.name}_t{t:03d}_b{n:03d}_v{k:02d}_roll{roll:+05.0f}.png"), bgr)   # as data/raw/good
        if hasattr(inspector, "run_frame"):   # --detector v5: own crop centred on the brick, per-view threshold
            crop, ins, amap = inspector.run_frame(bgr, roll)
        else:                                 # MVP inspector (default)
            crop = cut(rgb, CROP_BOX, inspector.size)
            ins, amap = inspector.run([crop])
        mask = getattr(inspector, "last_mask", None)
        _log(ins, crop, amap, f"b{n:03d}v{k:02d}", inspector.cfg, mask)    # runs/inspect/decisions.jsonl
        b = find_brick(bgr, side.fx, crop=tuple(CROP_BOX[:3]))
        in_crop += bool(b and b["in_crop"])
        vis = overlay(crop, amap, mask)
        cv2.imwrite(str(out / f"t{t:03d}_b{n:03d}_v{k:02d}_{ins.outcome}_{ins.score:.3f}.jpg"), vis)
        emit("frame", cv2.imencode(".jpg", vis)[1].tobytes())
        per_view.append({"roll": round(float(roll), 1), "outcome": ins.outcome, "score": round(ins.score, 4),
                         "kind": getattr(ins, "kind", "image"), "image_score": getattr(ins, "image_score", None),
                         "brick_in_crop": bool(b and b["in_crop"]), "ms": round(ins.latency_ms["patchcore"], 1)})
        if worst is None or (rank[ins.outcome], ins.score) > (rank[worst.outcome], worst.score):
            worst = ins
        print(f"  view {k + 1}/{len(rolls)} roll {roll:+.0f}: {ins.outcome} {getattr(ins, 'kind', 'image')} score "
              f"{ins.score:.3f} (threshold {ins.threshold:.3f}), brick in crop: {bool(b and b['in_crop'])}", flush=True)
    n_bad = sum(v["outcome"] == "bad" for v in per_view)
    if n_bad >= min_bad:
        route = "bad"
    elif any(v["outcome"] == "uncertain" for v in per_view):
        route = inspector.cfg["decision"]["uncertain_route"]
    else:
        route = "good"
        if n_bad:
            print(f"  {n_bad} defective view(s), fewer than --min-bad-views {min_bad}: good", flush=True)
    # v5 found no brick in ANY view = the gripper is empty (a false "lifted"): pick again, don't place air on green
    no_brick = bool(per_view) and all(v["kind"] == "v5-nobrick" for v in per_view)
    dropped = no_brick or (check_drop and in_crop == 0)
    return {"verdict": route, "worst": worst.outcome, "max_score": round(worst.score, 4),
            "threshold": round(worst.threshold, 4), "bad_views": n_bad, "views": per_view, "dropped": dropped,
            "no_brick": no_brick,
            "hold_cmd": insp}


def pick_or_hand(arm: Arm, pick: Policy | None, args, n: int, t: int, out: Path) -> tuple[bool, dict]:
    from record_pick import PickJudge

    emit("state", "PRESENT", brick=n, note=f"try {t}")
    if pick is None:   # --hand-pick: the arm waits at the inspect pose with the gripper open
        pose = INSPECT.copy()
        pose[GRIP] = GRIP_OPEN
        arm.glide(pose, min_s=2.0)
        WAITING_INPUT[0] = True
        try:
            answer = input(f"brick {n}: put a brick between the fingers, Enter = go (q = stop, go home): ")
        except KeyboardInterrupt:
            answer = ""
        finally:
            WAITING_INPUT[0] = False
        check_stop()
        if answer.strip().lower() == "q":
            raise Stop("quit")
        pose[GRIP] = GRIP_HOLD
        arm.glide(pose, min_s=1.5)
        arm.hold(0.5)
        return True, {"task": "hand", "s": 0.0}
    arm.glide(START, min_s=3.0)
    arm.hold(0.5)
    return run_model(arm, pick, args.pick_task, judged(PickJudge(hold=PICK_HOLD, still_tol=PICK_STILL_TOL), "lifted", args), args.pick_timeout, args.exec_steps,
                     args.async_lead if args.async_chunks else 0, ticks_csv=out / "ticks" / f"t{t:03d}_pick.csv")


FAILED_TRIES = [0]   # failed tries since the last placed brick (the dashboard's "retries" of the next brick)


def cycle(arm, side, inspector, pick, place, args, t: int, n: int, out: Path, log) -> bool:
    """One TRY: pick -> inspect -> place. t = try number (every pick attempt), n = the brick number it would get.
    Only a placed brick counts as a brick (--bricks N = stop after N placed). A failed pick is just a try: its brick
    is let go at the start pose (the next try's glide opens the gripper) and the next try picks whatever is there."""
    from record_pick import PlaceJudge

    t0 = time.time()
    rec = {"try": t, "brick": None}

    def done(result: str) -> bool:
        rec.update({"result": result, "cycle_s": round(time.time() - t0, 1)})
        log.write(json.dumps(rec, default=str) + "\n")
        log.flush()
        return result == "placed"

    ok, rec["pick"] = pick_or_hand(arm, pick, args, n, t, out)
    if not ok:
        FAILED_TRIES[0] += 1
        why = rec["pick"].get("status", "")
        print(f"try {t}: no grasp ({why}, gripper {rec['pick'].get('gripper_end')}): next try", flush=True)
        emit("log", f"try {t}: no grasp ({why})")
        return done("no grasp")
    rec["inspect"] = inspect(arm, side, inspector, args.views, out, n, args.drop_check, args.min_bad_views, t)
    live_cam(True)   # heatmaps done: back to the live overhead camera
    if rec["inspect"]["dropped"]:   # v5 saw no brick in any view, or (--drop-check) none fully in the crop
        FAILED_TRIES[0] += 1
        if rec["inspect"]["no_brick"]:
            print(f"try {t}: empty pick (detector v5 found no brick in any view): next try", flush=True)
            emit("log", f"try {t}: empty pick (no brick seen)")
            return done("empty pick")
        print(f"try {t}: no brick in the inspection crop (--drop-check): next try", flush=True)
        emit("log", f"try {t}: dropped? (no brick in the crop)")
        return done("dropped")

    verdict = rec["inspect"].pop("verdict")
    hold_cmd = rec["inspect"].pop("hold_cmd")
    task = TASK_PLACE_BLUE if verdict == "bad" else TASK_PLACE_GREEN
    plate = "blue" if verdict == "bad" else "green"
    print(f"try {t}: verdict {verdict.upper()} (worst view {rec['inspect']['worst']}, max score "
          f"{rec['inspect']['max_score']}) -> {plate} plate", flush=True)

    emit("state", "UNROTATE", brick=n)
    back = hold_cmd.copy()
    back[ROLL] = PLACE_START[ROLL]
    arm.glide(back)
    target = PLACE_START.copy()
    # never open wider than the brick is held: GRIP_HOLD (17.2) is the 2x2-flat width from the place demos, and
    # setting it opened the fingers on thin / side-held bricks (8-12) so they fell here (run 1206-1127 try 4)
    target[GRIP] = min(GRIP_HOLD, hold_cmd[GRIP])
    rec["place_start_error"] = round(arm.settle(target), 2)

    emit("state", "PLACE", brick=n)
    ok, rec["place"] = run_model(arm, place, task, judged(PlaceJudge(), "released", args), args.place_timeout,
                                 args.exec_steps, args.async_lead if args.async_chunks else 0,
                                 ticks_csv=out / "ticks" / f"t{t:03d}_place.csv")

    emit("state", "RETURN", brick=n)
    arm.cmd = arm.state()   # start the scripted moves from where the model left the arm
    up = arm.cmd.copy()
    up[LIFT] -= RAISE
    arm.glide(up)
    pose = START.copy() if pick is not None else INSPECT.copy()
    pose[GRIP] = START[GRIP] if pick is not None else GRIP_OPEN
    arm.glide(pose, min_s=2.0)

    rec.update({"verdict": verdict, "plate": plate})
    if not ok:   # the place judge never saw a release: not counted as a brick
        FAILED_TRIES[0] += 1
        print(f"try {t}: PLACE TIMEOUT ({plate} plate): not counted as a brick", flush=True)
        emit("log", f"try {t}: place timeout ({plate} plate)")
        return done("place timeout")
    rec["brick"] = n
    placed = done("placed")
    ms = [p["policy_ms"] for p in (rec["pick"], rec["place"]) if p.get("policy_ms")]
    emit("brick", n, verdict, plate=plate, cycle_s=rec["cycle_s"], retries=FAILED_TRIES[0],
         policy_ms=float(np.mean(ms)) if ms else None)
    FAILED_TRIES[0] = 0
    print(f"try {t}: brick {n} placed on the {plate} plate, try took {rec['cycle_s']} s", flush=True)
    return placed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick-model", help="pick export dir (exports/openvino); required unless --hand-pick")
    ap.add_argument("--place-model", default=PLACE_MODEL, help="place export dir (one model, green and blue)")
    ap.add_argument("--hand-pick", action="store_true", help="no pick model: hand the brick in at the inspect pose")
    ap.add_argument("--pick-task", default=TASK_PICK, help="exact pick task text the pick model was trained on")
    ap.add_argument("--pick-cams", default="overhead,wrist", help="cameras the pick model was trained on")
    ap.add_argument("--place-cams", default="overhead,wrist", help="cameras the place model was trained on")
    ap.add_argument("--policy-device", default="GPU", help="OpenVINO device for both policies (GPU = iGPU)")
    ap.add_argument("--views", type=int, default=4, help="wrist angles to inspect (1 = no rotation)")
    ap.add_argument("--min-bad-views", type=int, default=1,
                    help="defective views needed for a defect verdict (a mark is usually seen in 1-2 of 4 views)")
    ap.add_argument("--bricks", type=int, default=0,
                    help="stop after N bricks PLACED (0 = until Ctrl+C / STOP); failed tries don't count")
    ap.add_argument("--retries", type=int, default=2, help="(unused since 6 Dec: every pick is a try, no limit)")
    ap.add_argument("--async-chunks", action="store_true",
                    help="predict the next chunk while the arm moves (no pause per chunk); default off")
    ap.add_argument("--async-lead", type=int, default=5,
                    help="with --async-chunks: start the next prediction this many 30 Hz ticks early (5 = 167 ms)")
    ap.add_argument("--end-on-event", action="store_true",
                    help="end the pick once the judge says 'lifted' and the place once 'released' (for --event-s), "
                         "instead of waiting for 1 s of stillness")
    ap.add_argument("--event-s", type=float, default=0.3, help="with --end-on-event: how long the event must hold")
    ap.add_argument("--exec-steps", type=int, default=25, help="actions run from each 50-action chunk")
    ap.add_argument("--pick-timeout", type=float, default=30.0, help="seconds before a pick try gives up")
    ap.add_argument("--place-timeout", type=float, default=20.0)
    ap.add_argument("--max-rel", type=float, default=25.0, help="per-step joint cap for model actions (0 = off)")
    ap.add_argument("--drop-check", action="store_true",
                    help="opt-in: treat 'no brick fully inside the crop box in any view' as dropped -> pick again")
    ap.add_argument("--no-drop-check", action="store_true", help="(default now; kept so old commands still work)")
    ap.add_argument("--out", type=Path, default=HERE.parent.parent / "runs" / "sort" / datetime.now().strftime("%m%d-%H%M"))
    ap.add_argument("--live-cam", default="overhead",
                    help="camera on the dashboard's live panel (overhead / wrist / none); the other is inset")
    ap.add_argument("--detector", choices=["mvp", "v5"], default="mvp",
                    help="defect detector: mvp (default: vision.toml PatchCore, the frozen MVP) or v5 "
                         "(models/patchcore_v5_tight_grey, vision/detector_v5.py, per-view thresholds)")
    ap.add_argument("--detector-device", type=str.upper, choices=["NPU", "GPU", "CPU"], default=None,
                    help="v5 only: NPU/GPU = backbone there + memory-bank search on the CPU (FP32); CPU = all on "
                         "the CPU (fallback if the NPU misbehaves). Default: vision.toml [models] device (NPU). "
                         "The MVP detector ignores it (frozen on vision.toml's device). Check: src/vision/check_v5_device.py")
    ap.add_argument("--no-camera-lock", action="store_true",
                    help="don't run lock_cameras.sh at the start pose (./sort --real -- --no-camera-lock)")
    ap.add_argument("--dry-run", action="store_true", help="print the settings and check the files, no hardware")
    a = ap.parse_args()

    pick_cams, place_cams = a.pick_cams.split(","), a.place_cams.split(",")
    for c in pick_cams + place_cams:
        if c not in SHORT_TO_STUDIO:
            sys.exit(f"unknown camera {c!r}; use {list(SHORT_TO_STUDIO)}")
    if not a.hand_pick and not a.pick_model:
        sys.exit("give --pick-model <export dir>, or --hand-pick to hand the brick in")
    for name, p in (("pick", None if a.hand_pick else a.pick_model), ("place", a.place_model)):
        if p and not Path(p).expanduser().exists():
            print(f"WARNING: {name} model not found: {p}", flush=True)

    from vision import config as vconfig
    vcfg = vconfig.load()
    pc = vconfig.path(vcfg["models"]["patchcore"])
    print(f"poses: start {START.tolist()}\n       inspect {INSPECT.tolist()}\n       place start {PLACE_START.tolist()}")
    rolls = [INSPECT[ROLL]] if a.views <= 1 else np.linspace(ROLL_LO, ROLL_HI, a.views).round(1).tolist()
    print(f"inspect: {a.views} view(s) at wrist_roll {rolls}, crop {CROP_BOX}, PatchCore {pc} on "
          f"{vcfg['models']['device']}, classifier {vcfg['models'].get('classifier') or 'off'}")
    det_dev = a.detector_device or vcfg["models"]["device"]
    if a.detector == "v5":
        where = "all on the CPU" if det_dev == "CPU" else f"{det_dev} backbone + CPU FP32 search, all-CPU if that fails"
        print(f"detector: v5 per-view (models/patchcore_v5_tight_grey, 330 px crop on the brick, {where}); "
              "the PatchCore line above is the MVP default, not used in this run")
    print(f"dashboard live camera: {a.live_cam}" + ("" if a.live_cam == "none" else " (+ inset), 4 fps"))
    print(f"tasks: pick {'(by hand)' if a.hand_pick else repr(a.pick_task)}; place {TASK_PLACE_GREEN!r} / "
          f"{TASK_PLACE_BLUE!r}; policies on {a.policy_device}; logs -> {a.out}")
    if not (pc / "model.xml").exists():
        print(f"WARNING: no PatchCore model at {pc}/model.xml (train it first: src/vision/README.md)")
    if a.dry_run:
        print("dry run: nothing opened or moved")
        return

    for f in (STOP_FILE, ESTOP_FILE):
        if f.exists():
            f.unlink()
            print(f"removed an old {f}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    from run_policy import make_robot
    from vision.inspector import Inspector

    if a.detector == "v5":
        from vision.detector_v5 import V5Inspector
        inspector = V5Inspector(device=det_dev)
        print(f"detector v5 loaded on {inspector.inner.devices['patchcore']}", flush=True)
    else:
        if a.detector_device:
            print(f"--detector-device {a.detector_device} ignored: the MVP detector stays on vision.toml's "
                  f"{vcfg['models']['device']} (its threshold was calibrated there)", flush=True)
        inspector = Inspector(vcfg)
    place = Policy(a.place_model, a.policy_device, place_cams)
    pick = None if a.hand_pick else Policy(a.pick_model, a.policy_device, pick_cams)
    side = SideCamera()
    robot = make_robot(tuple(sorted(set(pick_cams + place_cams))), None, a.max_rel, release_torque=False)
    robot.connect()
    global FEED
    if a.live_cam != "none":
        try:
            from dashboard.emit import CameraFeed
            other = next((c for c in robot.cameras if c != a.live_cam), None)
            FEED = CameraFeed(robot.cameras, main=a.live_cam, inset=other).start()
        except Exception as e:  # noqa: BLE001  never let the dashboard stop the arm
            print(f"(dashboard feed off: {e})", flush=True)
    log = (a.out / "cycles.jsonl").open("a")
    emit("state", "HOME", note="sort_cycle started")
    tries = placed = 0
    arm = None
    signal.signal(signal.SIGINT, on_sigint)   # Ctrl+C: once = stop + home, twice = freeze, 3x = quit at once
    print("Stop: Ctrl+C (or ./sort --stop) = drop the brick and go home; Ctrl+C twice (or ./sort --estop) = freeze.",
          flush=True)
    try:
        arm = Arm(robot)
        try:
            go_start(arm, lock=not a.no_camera_lock)
            while a.bricks == 0 or placed < a.bricks:
                tries += 1
                print(f"\n=== try {tries}  (brick {placed + 1}; {placed} placed so far) ===", flush=True)
                placed += cycle(arm, side, inspector, pick, place, a, tries, placed + 1, a.out, log)
            emit("state", "DONE")
            go_home(arm, f"{placed} brick(s) placed in {tries} tries", drop=False)
        except (Stop, KeyboardInterrupt) as e:
            emit("state", "STOP", note=str(e) or "Ctrl+C")
            go_home(arm, str(e) or "Ctrl+C")
    except EStop as e:
        if arm is not None:
            freeze(arm, str(e))
    finally:
        if FEED is not None:
            FEED.stop()
        log.close()
        side.close()
        robot.disconnect()   # torque stays on: the follower holds its pose
        print(f"logs: {a.out}", flush=True)


if __name__ == "__main__":
    main()
