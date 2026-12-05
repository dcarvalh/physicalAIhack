"""Find the best pose to present a brick to the inspection camera (side D415).

Peter teleoperates with the leader arm; the follower copies it. The inspection camera is shown live with the
detected brick, its size in pixels, estimated distance, offset from the crop centre and sharpness.
The white square is the inspection crop (plain wall only): the brick box turns green when it is fully inside.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/inspect_pose.py

Keys (in the camera window):
  space   snapshot now (joints + frame + metrics)
  s       roll sweep: hold the arm, turn wrist_roll through 8 angles, save a contact sheet, return to the leader
  q / Esc quit (follower keeps torque and holds its pose; leader stays free)
A snapshot is also taken automatically when the arm has been still for 1.5 s with a brick in view.
Output: runs/inspect_pose/<MMDD-HHMM>/ (snapshots, sweeps, poses.jsonl). Close any Studio session first.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_to_start import JOINTS, read_state  # noqa: E402

FOLLOWER_SERIAL = "5B8E115559"
LEADER_SERIAL = "5C93149332"
INSPECT_SERIAL = "243722061698"   # side / inspection D415
BRICK_M = 0.0318                  # Duplo 2x2 width
CROP = (420, 30, 440)             # x, y, size: largest plain-wall square in the inspection view (5 Dec)
ROLL_DEG_PER_UNIT = (3977 - 130) / 200 * 360 / 4096   # follower calibration: ~1.69 deg per normalized unit


def port_for(serial: str, what: str) -> str:
    hits = glob.glob(f"/dev/serial/by-id/*{serial}*")
    if not hits:
        sys.exit(f"{what} arm ({serial}) not found: is a Studio session holding it?")
    return hits[0]


def open_camera(serial: str):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    for _ in range(30):   # let auto exposure settle
        pipe.wait_for_frames()
    return pipe, intr


def grab(pipe) -> np.ndarray:
    return np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()


def find_brick(img: np.ndarray, fx: float, crop=CROP) -> dict | None:
    """Largest saturated red/orange/yellow/pink blob (the plates are blue/green/lilac)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    warm = ((h <= 35) | (h >= 140)) & (s >= 120) & (v >= 80)
    mask = cv2.morphologyEx(warm.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, hh, area = stats[i]
    if area < 800:
        return None
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img[y:y + hh, x:x + w], cv2.COLOR_BGR2GRAY)
    size = max(w, hh)
    return {
        "box": [int(x), int(y), int(w), int(hh)],
        "size_px": int(size),
        "dist_cm": round(100 * fx * BRICK_M / min(w, hh), 1),   # the narrow side is ~one brick face
        "offset_px": [int(cent[i][0] - (crop[0] + crop[2] / 2)), int(cent[i][1] - (crop[1] + crop[2] / 2))],
        "in_crop": bool(x >= crop[0] + 10 and y >= crop[1] + 10 and x + w <= crop[0] + crop[2] - 10
                        and y + hh <= crop[1] + crop[2] - 10),
        "sharp": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "solidity": round(float(area) / float(w * hh), 2),       # low = fingers cut into the brick
        "clipped": bool(x <= 2 or y <= 2 or x + w >= W - 2 or y + hh >= H - 2),
    }


def overlay(img: np.ndarray, b: dict | None, state: np.ndarray, note: str, crop=CROP) -> np.ndarray:
    out = img.copy()
    H, W = out.shape[:2]
    cx, cy, cs = crop
    cv2.rectangle(out, (cx, cy), (cx + cs, cy + cs), (255, 255, 255), 2)
    cv2.drawMarker(out, (cx + cs // 2, cy + cs // 2), (255, 255, 255), cv2.MARKER_CROSS, 40, 2)
    if b:
        x, y, w, h = b["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0) if b["in_crop"] else (0, 0, 255), 3)
        txt = (f"size {b['size_px']}px  ~{b['dist_cm']}cm  off {b['offset_px']}  sharp {b['sharp']}  "
               f"solid {b['solidity']}  {'IN CROP' if b['in_crop'] else 'OUTSIDE CROP'}")
    else:
        txt = "no brick"
    cv2.putText(out, txt, (10, 35), 0, 0.9, (0, 0, 0), 5)
    cv2.putText(out, txt, (10, 35), 0, 0.9, (255, 255, 255), 2)
    js = "  ".join(f"{j[:5]} {v:.0f}" for j, v in zip(JOINTS, state))
    for i, line in enumerate([js, note]):
        cv2.putText(out, line, (10, H - 50 + 30 * i), 0, 0.8, (0, 0, 0), 5)
        cv2.putText(out, line, (10, H - 50 + 30 * i), 0, 0.8, (255, 255, 0), 2)
    return out


def send(robot, pose: np.ndarray):
    robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, pose)})


def glide(robot, a: np.ndarray, b: np.ndarray, seconds: float, fps: int = 30):
    n = max(1, int(seconds * fps))
    for i in range(1, n + 1):
        s = i / n
        send(robot, a + (b - a) * (3 * s**2 - 2 * s**3))
        time.sleep(1 / fps)


def leader_pose(leader) -> np.ndarray:
    act = leader.get_action()
    return np.array([act[f"{j}.pos"] for j in JOINTS], dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"runs/inspect_pose/{datetime.now():%m%d-%H%M}")
    ap.add_argument("--sweep", type=float, default=100.0, help="roll sweep span in normalized units (±span/2)")
    ap.add_argument("--full", action="store_true",
                    help="sweep the whole calibrated roll range -98..98 (~330 deg) instead of base±sweep/2")
    ap.add_argument("--views", type=int, default=8, help="views per sweep (even number)")
    ap.add_argument("--still", type=float, default=1.5, help="seconds still before an auto snapshot")
    args = ap.parse_args()

    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "poses.jsonl").open("a")

    robot = make_robot_from_config(SOFollowerRobotConfig(
        port=port_for(FOLLOWER_SERIAL, "follower"), id="follower", use_degrees=False,
        disable_torque_on_disconnect=False))
    leader = make_teleoperator_from_config(SOLeaderTeleopConfig(
        port=port_for(LEADER_SERIAL, "leader"), id="leader", use_degrees=False))
    robot.connect()
    leader.connect()
    pipe, intr = open_camera(INSPECT_SERIAL)
    print(f"inspection camera fx={intr.fx:.0f}px; output {out}", flush=True)

    # Ease the follower onto the leader instead of jumping.
    glide(robot, read_state(robot), leader_pose(leader), 3.0)

    cv2.namedWindow("inspect", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("inspect", 1280, 720)
    n_snap = n_sweep = 0
    hist: list[tuple[float, np.ndarray]] = []
    auto_armed = True
    note = "teleop: present the brick. space=snap  s=roll sweep  q=quit"

    def snapshot(img, b, state, kind):
        nonlocal n_snap
        n_snap += 1
        name = f"snap_{n_snap:02d}"
        cv2.imwrite(str(out / f"{name}.jpg"), img)
        cv2.imwrite(str(out / f"{name}_annot.jpg"), overlay(img, b, state, f"{name} ({kind})"))
        x, y, s = CROP
        cv2.imwrite(str(out / f"{name}_crop256.jpg"), cv2.resize(img[y:y + s, x:x + s], (256, 256)))
        rec = {"name": name, "kind": kind, "t": time.time(), "joints": dict(zip(JOINTS, state.round(1).tolist())),
               "brick": b}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        return name

    try:
        while True:
            target = leader_pose(leader)
            send(robot, target)
            img = grab(pipe)
            state = read_state(robot)
            b = find_brick(img, intr.fx)

            now = time.time()
            hist = [(t, s) for t, s in hist if now - t <= args.still] + [(now, state)]
            span = np.ptp(np.stack([s for _, s in hist]), axis=0).max()
            still = now - hist[0][0] >= args.still * 0.95 and span < 1.5
            if not still:
                auto_armed = True
            elif auto_armed and b:
                note = f"auto {snapshot(img, b, state, 'auto')}"
                auto_armed = False

            cv2.imshow("inspect", overlay(img, b, state, note))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                note = f"saved {snapshot(img, b, state, 'key')}"
            if k == ord("s"):
                n_sweep += 1
                base = state.copy()
                name = snapshot(img, b, state, f"sweep_{n_sweep:02d}_base")
                if args.full:
                    rolls = np.linspace(-98, 98, args.views)
                else:
                    rolls = np.clip(base[4] + np.linspace(-args.sweep / 2, args.sweep / 2, args.views), -98, 98)
                tiles, rows = [], []
                pose = base.copy()
                for r in rolls:
                    nxt = base.copy()
                    nxt[4] = r
                    glide(robot, pose, nxt, max(0.6, abs(nxt[4] - pose[4]) / 60))   # <= 60 units/s
                    pose = nxt
                    time.sleep(0.4)
                    for _ in range(3):   # drop buffered frames
                        im = grab(pipe)
                    bb = find_brick(im, intr.fx)
                    st = read_state(robot)
                    rows.append({"roll": round(float(st[4]), 1),
                                 "roll_deg_from_base": round(float(st[4] - base[4]) * ROLL_DEG_PER_UNIT),
                                 "brick": bb})
                    t = overlay(im, bb, st, f"roll {st[4]:.0f} ({(st[4] - base[4]) * ROLL_DEG_PER_UNIT:+.0f} deg)")
                    tiles.append(cv2.resize(t, (640, 360)))
                    cv2.imshow("inspect", t)
                    cv2.waitKey(1)
                back = leader_pose(leader)
                glide(robot, pose, back, max(1.5, abs(back[4] - pose[4]) / 60))
                sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)])
                cv2.imwrite(str(out / f"sweep_{n_sweep:02d}.jpg"), sheet)
                log.write(json.dumps({"name": f"sweep_{n_sweep:02d}", "base": name, "views": rows}) + "\n")
                log.flush()
                cv2.imshow("sweep", cv2.resize(sheet, (960, 1080)))
                note = f"saved sweep_{n_sweep:02d} (base {name})"
                hist.clear()
    finally:
        log.close()
        pipe.stop()
        leader.disconnect()
        robot.disconnect()   # torque stays on: the follower holds its pose
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
