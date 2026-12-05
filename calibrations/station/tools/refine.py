"""Offline: fit joint zero offsets + wrist mount + board pose to recorded wrist views."""
import json, sys
from dataclasses import replace
from pathlib import Path
import cv2, mujoco, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from classic.calibration import body_pose, transform
from classic.config import load
from classic.scene import build

S = json.load(open(sys.argv[1]))
cfg = load(Path("classic/local-station.toml"))
model = build(replace(cfg, items=[])); d = mujoco.MjData(model)
qs = np.array([s["q"] for s in S]); objs = [np.array(s["obj"], np.float32) for s in S]; uvs = [np.array(s["uv"], np.float32) for s in S]

def hand(q):
    d.qpos[:] = 0; d.qpos[:6] = q; mujoco.mj_kinematics(model, d)
    return np.linalg.inv(body_pose(d, "base")) @ body_pose(d, "gripper")

rms, K, dist, rv, tv = cv2.calibrateCamera(objs, uvs, (640, 480), None, None, flags=cv2.CALIB_FIX_K3)
print(f"intrinsics RMS {rms:.3f} px, n views {len(S)}, corners {sum(len(o) for o in objs)}")

def pose(p): return transform(R.from_rotvec(p[:3]).as_matrix(), p[3:6])

def boards(dq, mount):
    return [hand(np.r_[q[:5] + dq, q[5]]) @ mount @ transform(cv2.Rodrigues(v)[0], t) for q, v, t in zip(qs, rv, tv)]

def init(dq):
    H = [hand(np.r_[q[:5] + dq, q[5]]) for q in qs]
    r, t = cv2.calibrateHandEye([h[:3, :3] for h in H], [h[:3, 3] for h in H], rv, tv, method=cv2.CALIB_HAND_EYE_PARK)
    m = transform(r, t); B = boards(dq, m)
    b = transform(R.from_matrix([x[:3, :3] for x in B]).mean().as_matrix(), np.mean([x[:3, 3] for x in B], 0))
    return m, b

def resid(x, fit_dq=True):
    dq = x[:5] if fit_dq else np.zeros(5); m = pose(x[5:11]); b = pose(x[11:17]); out = []
    for q, o, uv in zip(qs, objs, uvs):
        cb = np.linalg.inv(hand(np.r_[q[:5] + dq, q[5]]) @ m) @ b
        p, _ = cv2.projectPoints(o, cv2.Rodrigues(cb[:3, :3])[0], cb[:3, 3], K, dist)
        out.append((p.reshape(-1, 2) - uv.reshape(-1, 2)).ravel())
    return np.concatenate(out)

def pack(dq, m, b):
    return np.r_[dq, R.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3], R.from_matrix(b[:3, :3]).as_rotvec(), b[:3, 3]]

def spread(dq, m):
    B = boards(dq, m); c = np.array([x[:3, 3] for x in B])
    return 1000 * np.linalg.norm(c - c.mean(0), axis=1)

m0, b0 = init(np.zeros(5))
print(f"no offsets: board spread max {spread(np.zeros(5), m0).max():.1f} mm")
f0 = least_squares(lambda x: resid(np.r_[np.zeros(5), x[5:]], False), pack(np.zeros(5), m0, b0), loss="huber", f_scale=2)
print(f"no offsets, joint fit: reprojection RMS {np.sqrt(np.mean(f0.fun**2)):.2f} px")
lb = np.full(17, -np.inf); ub = np.full(17, np.inf); lb[:5] = -np.radians(10); ub[:5] = np.radians(10)
x0 = f0.x.copy(); x0[:5] = 0
f = least_squares(resid, x0, bounds=(lb, ub), x_scale=np.r_[np.full(5, .02), np.full(3, .05), np.full(3, .01), np.full(3, .05), np.full(3, .01)], loss="soft_l1", f_scale=2)
dq = f.x[:5]; m = pose(f.x[5:11]); b = pose(f.x[11:17])
print(f"with offsets: reprojection RMS {np.sqrt(np.mean(f.fun**2)):.2f} px")
print("joint offsets (deg) pan,lift,elbow,flex,roll:", np.round(np.degrees(dq), 2))
print(f"with offsets: board spread max {spread(dq, m).max():.1f} mm, per-view:", np.round(spread(dq, m), 1))
print("mount xyz (gripper frame):", np.round(m[:3, 3], 4), "board origin (base):", np.round(b[:3, 3], 4))
np.savez(sys.argv[2], dq=dq, mount=m, board=b, K=K, dist=dist)
