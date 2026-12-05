"""Large-motion motorised wrist/tripod calibration. Torque stays on. --dry plans only."""
import json, sys, time
from dataclasses import replace
from pathlib import Path

import cv2, mujoco, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from classic.calibrate import BOARD, corners, solve
from classic.calibration import body_pose, matrix, transform
from classic.calibration_motion import CalibrationMotion
from classic.config import load
from classic.hardware import Hardware
from classic.motion import INTERVAL, joint_targets
from classic.scene import build

DRY = "--dry" in sys.argv
OUT = Path(sys.argv[-1])
PREV = json.load(open(Path(__file__).parent.parent / "local-cameras.json"))["cameras"]
SPEED = 0.35
TABLE_CLEAR = 0.035          # clears a 24 mm brick with margin
KEEP_OUT = (np.array([0.27, 0.28, 0.09]), 0.12)   # inspection camera: sphere centre, radius
N_VIEWS = 36
JOINTS5 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class _S:
    def __init__(s, m): s.model = m


cfg = load(Path("classic/local-station.toml"))
model = build(replace(cfg, items=[]))
motion = CalibrationMotion(_S(model))
probe = mujoco.MjData(model)
lo, hi = model.jnt_range[[model.joint(n).id for n in JOINTS5]].T
lo, hi = lo + .05, hi - .05
MOUNT = np.array(PREV["wrist"]["parent_from_camera"])
KW = matrix(PREV["wrist"]["intrinsics"])
W, H = PREV["wrist"]["size"]
BOARD_PTS = BOARD.getChessboardCorners()


def fk(q):
    probe.qpos[:] = 0; probe.qpos[:len(q)] = q
    mujoco.mj_forward(model, probe)
    return np.linalg.inv(body_pose(probe, "base")) @ body_pose(probe, "gripper")


def cam_pose(q):
    return fk(q) @ MOUNT


def keep_out_ok(q):
    fk(q)
    c, r = KEEP_OUT
    for g in motion.clearance_geoms:
        if np.linalg.norm(probe.geom_xpos[g] - c) - model.geom_rbound[g] < r:
            return False
    return True


def safe(q, floor=TABLE_CLEAR):
    if np.any(q[:5] < lo) or np.any(q[:5] > hi): return "limits"
    if motion.table_clearance(q) < floor: return "table"
    if not keep_out_ok(q): return "keep-out"
    probe.qpos[:] = 0; probe.qpos[:6] = q; mujoco.mj_forward(model, probe)
    if (c := motion.collision(probe)): return "collision " + c
    return None


FOLDED = np.r_[np.clip(np.radians([0, -97, 96, 45, -80]), lo, hi), 0.0]
REST = FOLDED  # physical rest pose (self-contact); exempt near it


def near_rest(q):
    return REST is not None and np.abs(q[:5] - REST[:5]).max() < np.radians(8)


def path_ok(a, b):
    floor = min(TABLE_CLEAR, motion.table_clearance(a), motion.table_clearance(b)) - .001
    n = max(10, int(np.abs(b - a).max() / .03))
    for t in np.linspace(0, 1, n + 1):
        q = a + (b - a) * t
        if motion.table_clearance(q) < floor or not keep_out_ok(q):
            return False
        if near_rest(q): continue
        probe.qpos[:] = 0; probe.qpos[:6] = q; mujoco.mj_forward(model, probe)
        if motion.collision(probe): return False
    return True


def visible(q, base_board):
    cam_board = np.linalg.inv(cam_pose(q)) @ base_board
    p = (cam_board[:3, :3] @ BOARD_PTS.T + cam_board[:3, 3:]).T
    if np.any(p[:, 2] < .05): return 0
    uv = (KW @ (p / p[:, 2:]).T).T[:, :2]
    return int(np.sum((uv[:, 0] > 25) & (uv[:, 0] < W - 25) & (uv[:, 1] > 25) & (uv[:, 1] < H - 25)))


def ik(pos, look, roll, seed):
    z = look / np.linalg.norm(look)
    ref = np.array([0, 0, 1.0]) if abs(z[2]) < .9 else np.array([1.0, 0, 0])
    x = np.cross(ref, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    want = np.column_stack((x, y, z)) @ R.from_rotvec([0, 0, roll]).as_matrix()

    def res(q5):
        T = cam_pose(np.r_[q5, seed[5]])
        e = R.from_matrix(want.T @ T[:3, :3]).as_rotvec()
        return np.r_[T[:3, 3] - pos, .08 * e[:2], .02 * e[2]]
    fit = least_squares(res, np.clip(seed[:5], lo, hi), bounds=(lo, hi))
    q = np.r_[fit.x, seed[5]]
    T = cam_pose(q)
    pos_err = np.linalg.norm(T[:3, 3] - pos)
    ang = np.degrees(np.arccos(np.clip(T[:3, 2] @ z, -1, 1)))
    return q, pos_err, ang


def board_in_base(st):
    f = st.capture("overview"); m = corners(f.rgb)
    pts, uv = m
    k = matrix(PREV["overview"]["intrinsics"])
    ok, v, p = cv2.solvePnP(pts, uv, k, None)
    return np.array(PREV["overview"]["parent_from_camera"]) @ transform(cv2.Rodrigues(v)[0], p)


def plan(start, base_board):
    centre = (base_board @ np.r_[0.125, 0.0875, 0, 1])[:3]
    print("board centre (base):", np.round(centre, 3))
    # Raised safe pose: camera 28 cm above the board centre, looking down.
    home = None
    for seed in (start, np.r_[0, -1.0, 1.0, 1.2, start[4], start[5]]):
        q, pe, ang = ik(centre + [0, 0, .22], np.array([0, 0, -1.0]), 0, seed)
        if pe < .01 and ang < 10 and safe(q) is None:
            home = q; break
    if home is None: raise SystemExit("no safe raised pose")
    print("safe pose q:", np.round(home, 3), "visible corners", visible(home, base_board))
    rng = np.random.default_rng(23); views = []; why = {}
    grid = np.array([(base_board @ np.r_[u, v, 0, 1])[:3] for u in np.linspace(0, .25, 6) for v in np.linspace(0, .175, 5)])
    far_cut = np.median(np.linalg.norm(grid[:, :2], axis=1))
    print("board reach (m): near", round(np.linalg.norm(grid[:, :2], axis=1).min(), 3),
          "far", round(np.linalg.norm(grid[:, :2], axis=1).max(), 3))
    n_far = 0
    for i in range(8000):
        far = n_far < N_VIEWS // 2
        h = rng.uniform(.10, .38); tilt = np.radians(rng.uniform(0, 50))
        az = rng.uniform(-np.pi, np.pi); roll = np.radians(rng.uniform(-70, 70))
        aim = (base_board @ np.r_[rng.uniform(.03, .22), rng.uniform(.03, .145), 0, 1])[:3]
        if far and np.linalg.norm(aim[:2]) < far_cut: continue
        d = np.r_[np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)]
        pos = aim + d * h / np.cos(tilt)
        q, pe, ang = ik(pos, aim - pos, roll, home)
        if pe > .01 or ang > 10: why["ik"] = why.get("ik", 0) + 1; continue
        if abs(q[0] - home[0]) > np.radians(50) or np.any(np.abs(q[1:4] - home[1:4]) > np.radians(70)) or abs(q[4] - home[4]) > np.radians(90):
            why["span"] = why.get("span", 0) + 1; continue
        if (r := safe(q)): why[r.split()[0]] = why.get(r.split()[0], 0) + 1; continue
        if visible(q, base_board) < 25: why["vis"] = why.get("vis", 0) + 1; continue
        if not (path_ok(home, q)): why["path"] = why.get("path", 0) + 1; continue
        views.append((q, h, np.degrees(tilt), np.degrees(roll)))
        n_far += far
        if len(views) == N_VIEWS: break
    print("rejections:", why)
    return home, views


def route(a, b):
    """Joint-space route a->b, via one intermediate pose if the straight path is unsafe."""
    if path_ok(a, b): return [b]
    import itertools
    for k in range(1, 5):
        for first in itertools.combinations(range(5), k):
            via = a.copy(); via[list(first)] = b[list(first)]
            if (near_rest(via) or safe(via, min(TABLE_CLEAR, motion.table_clearance(a)) - .001) is None) and path_ok(a, via) and path_ok(via, b):
                return [via, b]
    return None


def go_route(st, target):
    r = route(st.joints(), target)
    if r is None: raise RuntimeError("no safe route")
    for q in r: go(st, q)


def go(st, target):
    a = st.joints()
    if not path_ok(a, target): raise RuntimeError("unsafe path")
    for q in joint_targets(a, target, SPEED):
        st.command(q, INTERVAL)
    st.command(target, .3)


with Hardware(cfg, calibrating=True) as st:
    st.arm.config.disable_torque_on_disconnect = False
    start = st.joints()
    print("start q:", np.round(start, 3), "table mm", round(1000 * motion.table_clearance(start), 1))
    base_board = board_in_base(st)
    tripods = {}
    for name in cfg.cameras.keys() - {"wrist"}:
        f = st.capture(name); m = corners(f.rgb)
        print(name, "corners:", None if m is None else len(m[0]))
        pts, uv = m if m is not None else (None, None)
        tripods[name] = (pts, uv, f.rgb.shape[1::-1], f.intrinsics)
    home, views = plan(start, base_board)
    qs = np.array([v[0] for v in views])
    print(f"{len(views)} views. heights {min(v[1] for v in views)*100:.0f}-{max(v[1] for v in views)*100:.0f} cm,"
          f" tilt up to {max(v[2] for v in views):.0f} deg, roll {min(v[3] for v in views):.0f}..{max(v[3] for v in views):.0f} deg")
    print("joint span (deg):", dict(zip(JOINTS5, np.round(np.degrees(qs[:, :5].max(0) - qs[:, :5].min(0))))))
    r = route(start, home)
    if r is None: raise SystemExit("cannot reach safe pose from start")
    print("route to safe pose:", [np.round(q, 2) for q in r])
    if DRY: raise SystemExit(0)
    samples, raw = [], []
    try:
        print('moving to home (folded rest) pose', flush=True)
        go_route(st, np.r_[FOLDED[:5], start[5]]); time.sleep(1.0)
        print('at home pose; going to raised safe pose', flush=True)
        go_route(st, home); time.sleep(.5)
        for i, (q, h, tilt, roll) in enumerate(views):
            go(st, q); time.sleep(.8)
            before = st.gripper_in_base(); fr = st.capture("wrist"); hand = st.gripper_in_base(); qq = st.joints()
            go(st, home)
            if not np.allclose(before, hand, atol=.005): print(i, "moving, skip"); continue
            m = corners(fr.rgb)
            if m is None: print(i, "too few corners"); continue
            samples.append((hand, *m)); raw.append(dict(q=qq.tolist(), obj=m[0].tolist(), uv=m[1].tolist()))
            Path(str(OUT) + ".samples.json").write_text(json.dumps(raw))
            print(f"view {len(samples)} ({len(m[0])} corners, h {h*100:.0f} cm, tilt {tilt:.0f}, roll {roll:.0f})", flush=True)
        Path(str(OUT) + ".samples.json").write_text(json.dumps(raw))
        if len(samples) < 18: raise SystemExit(f"only {len(samples)} views")
        entries = solve(samples, fr.rgb.shape[1::-1], tripods, False, cfg.inspection_camera)
        for name in tripods: entries[name]["realsense"] = st.realsense_calibration(name)
        OUT.write_text(json.dumps(dict(version=1, cameras=entries), indent=2, allow_nan=False) + "\n")
        print("Saved", OUT)
    finally:
        print("returning to rest pose")
        rest = np.r_[FOLDED[:5], start[5]]
        try:
            go_route(st, home); go_route(st, rest)
        except Exception as e:
            print("warning on return:", e)
