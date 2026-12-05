"""Re-solve with fitted zero offsets (already in local-station.toml); capture tripods without moving the arm."""
import json, sys
from pathlib import Path
import mujoco, numpy as np
from classic.calibrate import corners, solve
from classic.config import load
from classic.hardware import Hardware

S = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2])
dq = np.load(sys.argv[3])["dq"]
cfg = load(Path("classic/local-station.toml"))
with Hardware(cfg, calibrating=True) as st:
    st.arm.config.disable_torque_on_disconnect = False
    def hand(q):
        st.probe.qpos[:6] = q; mujoco.mj_kinematics(st.model, st.probe)
        from classic.calibration import body_pose
        return np.linalg.inv(body_pose(st.probe, "base")) @ body_pose(st.probe, "gripper")
    # samples were recorded with zero_deg = 0, so add the fitted offsets
    samples = [(hand(np.r_[np.array(s["q"])[:5] + dq, s["q"][5]]), np.array(s["obj"], np.float32), np.array(s["uv"], np.float32)) for s in S]
    tripods = {}
    for name in cfg.cameras.keys() - {"wrist"}:
        f = st.capture(name); m = corners(f.rgb)
        print(name, "corners:", None if m is None else len(m[0]))
        pts, uv = m if m is not None else (None, None)
        tripods[name] = (pts, uv, f.rgb.shape[1::-1], f.intrinsics)
    entries = solve(samples, (640, 480), tripods, False, cfg.inspection_camera)
    for name in tripods: entries[name]["realsense"] = st.realsense_calibration(name)
    print("joints now (deg):", np.round(np.degrees(st.joints()), 1))
OUT.write_text(json.dumps(dict(version=1, cameras=entries), indent=2, allow_nan=False) + "\n")
print("Saved", OUT)
