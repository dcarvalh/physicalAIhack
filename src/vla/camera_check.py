"""Camera check before recording: are all three cameras live, sharp, well exposed and where they were?

Run it with the arms folded at home and the table clear (hands out of view):

    $PY src/vla/camera_check.py --save-reference   # once, when the scene looks right: blesses the reference
    $PY src/vla/camera_check.py [--show]          # any time: exit 0 = all PASS, 1 = a FAIL

It opens each camera exactly like record_pick.py (by serial), reads ~2 s and checks per camera:
  - resolution 1280x720 and fps >= 25, frames not frozen (identical consecutive frames)
  - exposure: mean brightness and blown-out pixels; sharpness (Laplacian) vs the reference
  - camera not moved: image shift vs the reference (phase correlation); overhead/side FAIL, wrist WARN
  - side camera: the inspection crop (poses.json) shows only plain wall
and Studio (warnings only, our recorder doesn't use it): environment cameras point at our serials,
and Studio's last arm connect gave each arm its right role (docs/STUDIO_BUGS.md #1).
Writes a contact sheet to runs/camera_check/<time>.jpg (reference in runs/camera_check/reference/).

record_pick.py runs the full check at startup and check_frames() (no reopen) on each GO.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import STUDIO_CAMERA_MAP  # noqa: E402

REPO = HERE.parents[1]
OUT = REPO / "runs" / "camera_check"
REF = OUT / "reference"
CAMS = ("overhead", "wrist", "side")
POSES = json.loads((HERE / "poses.json").read_text())
CROP = POSES["inspection_crop_xywh_1280x720"]          # x, y, w, h in the side frame
SIZE = (1280, 720)

# Thresholds (1280x720 pixels / 0-255 grey levels).
BRIGHT = (35.0, 215.0)       # mean grey level
BLOWN_MAX = 0.20             # fraction of pixels >= 250 (wrist sees ceiling lights at home: ~5%)
SHARP_REL = 0.45             # sharpness below this fraction of the reference = blurred / smudged
SHIFT_WARN, SHIFT_FAIL = 6.0, 15.0   # px the image moved vs the reference
CROP_STD_MAX, CROP_EDGE_MAX = 14.0, 0.02   # inspection crop must be plain wall
MIN_FPS = 25.0
MOVES_WITH_ARM = {"wrist"}   # shift only warns: depends on where the arm stopped

STUDIO = "http://localhost:7860/api"
STUDIO_PROJECT = "a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b"
STUDIO_ENV = "f04e7e6c-37e5-4bce-a8a0-e959134be098"
STUDIO_LOG = Path.home() / ".local/share/physicalai/logs/app.log"


# ---------------------------------------------------------------- image measures
def _grey_small(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


def stats(rgb: np.ndarray) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    half = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA)
    return {"bright": float(g.mean()), "blown": float((g >= 250).mean()),
            "sharp": float(cv2.Laplacian(half, cv2.CV_64F).var())}


def shift_px(rgb: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """How far the image moved vs the reference (px at 1280x720) and the match strength (0..1)."""
    a, b = (np.float32(_grey_small(x)) for x in (rgb, ref))
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(b, a, win)
    return float(np.hypot(dx, dy) * SIZE[0] / 320), float(resp)


def crop_plain(rgb: np.ndarray) -> tuple[float, float]:
    x, y, w, h = CROP
    g = cv2.cvtColor(rgb[y:y + h, x:x + w], cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    return float(g.std()), float((cv2.Canny(g, 40, 120) > 0).mean())


def load_reference() -> dict | None:
    meta = REF / "reference.json"
    if not meta.exists():
        return None
    ref = json.loads(meta.read_text())
    for c in CAMS:
        img = cv2.imread(str(REF / f"{c}.png"))
        if img is not None:
            ref[c]["img"] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return ref


def check_frames(frames: dict, ref: dict | None, crop: bool = True) -> list[tuple[str, str, str]]:
    """Checks on one frame per camera (RGB uint8). Returns (camera, PASS|WARN|FAIL, message) rows.
    crop=False skips the plain-wall test of the inspection crop (the arm is in it at the start pose).

    Cheap (a few ms): record_pick.py calls it on every GO with the frames it already has.
    """
    rows = []
    for c in CAMS:
        img = frames.get(c)
        if img is None:
            rows.append((c, "FAIL", "no frame"))
            continue
        if img.shape[:2] != SIZE[::-1]:
            rows.append((c, "FAIL", f"size {img.shape[1]}x{img.shape[0]}, want {SIZE[0]}x{SIZE[1]}"))
            continue
        s = stats(img)
        if not BRIGHT[0] <= s["bright"] <= BRIGHT[1]:
            rows.append((c, "FAIL", f"brightness {s['bright']:.0f} outside {BRIGHT[0]:.0f}-{BRIGHT[1]:.0f} "
                                    "(covered, lights, exposure?)"))
        if s["blown"] > BLOWN_MAX:
            rows.append((c, "WARN", f"{s['blown']:.0%} of pixels blown out"))
        r = (ref or {}).get(c)
        if r:
            if s["sharp"] < SHARP_REL * r["sharp"]:
                rows.append((c, "FAIL" if c not in MOVES_WITH_ARM else "WARN",
                             f"blurred: sharpness {s['sharp']:.0f} vs {r['sharp']:.0f} in the reference "
                             "(smudge, focus, motion?)"))
            if "img" in r:
                d, resp = shift_px(img, r["img"])
                if d > SHIFT_FAIL:
                    lvl = "WARN" if c in MOVES_WITH_ARM else "FAIL"
                    rows.append((c, lvl, f"moved {d:.0f} px vs the reference (match {resp:.2f})"
                                 + ("" if lvl == "WARN" else ": put the camera back or re-save the reference")))
                elif d > SHIFT_WARN:
                    rows.append((c, "WARN", f"shifted {d:.0f} px vs the reference (match {resp:.2f})"))
                elif resp < 0.05:
                    rows.append((c, "WARN", f"scene looks different from the reference (match {resp:.2f})"))
        if c == "side" and crop:
            std, edges = crop_plain(img)
            if std > CROP_STD_MAX or edges > CROP_EDGE_MAX:
                rows.append((c, "FAIL", f"inspection crop not plain wall (std {std:.0f}, edges {edges:.1%}): "
                                        "something in front of the wall?"))
        if not any(row[0] == c for row in rows):
            rows.append((c, "PASS", f"bright {s['bright']:.0f}, sharp {s['sharp']:.0f}"))
    return rows


# ---------------------------------------------------------------- live capture
def capture(seconds: float = 2.0) -> tuple[dict, list]:
    """Open the three cameras like record_pick.py, read for `seconds`. Returns (last frames, rows)."""
    from lerobot.cameras.utils import make_cameras_from_configs
    from run_policy import camera_configs

    frames, rows = {}, []
    for c, cam in make_cameras_from_configs(camera_configs(CAMS)).items():
        try:
            t0 = time.perf_counter()
            cam.connect()
            t_open = time.perf_counter() - t0
            n, same = 0, 0
            prev = None
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                img = cam.async_read(timeout_ms=1000)
                small = img[::16, ::16]
                if prev is not None and np.array_equal(small, prev):
                    same += 1
                prev = small
                n += 1
            fps = n / (time.perf_counter() - t0)
            frames[c] = img
            if fps < MIN_FPS:
                rows.append((c, "FAIL", f"{fps:.1f} fps (want {MIN_FPS:.0f}+): USB bandwidth / cable?"))
            if n > 1 and same >= n - 1:
                rows.append((c, "FAIL", "frozen: every frame identical"))
            elif same > n // 3:
                rows.append((c, "WARN", f"{same}/{n} repeated frames"))
            rows.append((c, "INFO", f"opened in {t_open:.1f} s, {fps:.1f} fps, {img.shape[1]}x{img.shape[0]}"))
        except Exception as e:  # noqa: BLE001 - report, don't crash: the other cameras still get checked
            rows.append((c, "FAIL", f"cannot read: {type(e).__name__}: {e}"))
        finally:
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001
                pass
    return frames, rows


# ---------------------------------------------------------------- Studio (informational)
def studio_rows() -> list:
    from run_policy import (FOLLOWER_SERIAL, OVERHEAD_USB_SERIAL, SIDE_REALSENSE_SERIAL,  # noqa: PLC0415
                            WRIST_USB_SERIAL)
    leader_serial = "5C93149332"
    want = {"overhead": OVERHEAD_USB_SERIAL, "wrist": WRIST_USB_SERIAL, "side": SIDE_REALSENSE_SERIAL}
    rows = []
    try:
        env = json.load(urllib.request.urlopen(
            f"{STUDIO}/projects/{STUDIO_PROJECT}/environments/{STUDIO_ENV}", timeout=3))
    except Exception as e:  # noqa: BLE001
        return [("studio", "WARN", f"Studio API not reachable ({type(e).__name__}): skipped")]
    by_name = {c["name"]: c for c in env.get("cameras", [])}
    for studio_name, short in STUDIO_CAMERA_MAP.items():
        cam = by_name.get(studio_name)
        if cam is None:
            rows.append(("studio", "WARN", f"environment has no camera named {studio_name!r}"))
        elif str((cam.get("fingerprint") or {}).get("serial")) != want[short]:
            rows.append(("studio", "WARN", f"{studio_name.strip()!r} serial {cam['fingerprint'].get('serial')} "
                                           f"!= ours {want[short]}"))
    # Last role Studio gave each arm (stale port cache swaps them: docs/STUDIO_BUGS.md #1).
    roles = {}
    if STUDIO_LOG.exists():
        with open(STUDIO_LOG, errors="replace") as f:
            for line in f:
                m = re.search(r"SO-101 connected on \S*Serial_(\w+)-if00 \(role=(\w+)", line)
                if m:
                    roles[m.group(1)] = m.group(2)
    if roles.get(FOLLOWER_SERIAL) == "leader" or roles.get(leader_serial) == "follower":
        rows.append(("studio", "WARN", "Studio's last connect swapped the arms (follower opened as leader): "
                                       "restart the Studio backend before using Studio teleop/recording"))
    if not rows:
        rows.append(("studio", "PASS", "environment cameras match our serials"
                     + (", arm roles right" if roles else "")))
    return rows


# ---------------------------------------------------------------- report
def sheet(frames: dict, rows: list) -> np.ndarray:
    tiles = []
    for c in CAMS:
        img = frames.get(c)
        tile = np.zeros((360, 640, 3), np.uint8) if img is None else \
            cv2.cvtColor(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        if c == "side":
            x, y, w, h = (v // 2 for v in CROP)
            cv2.rectangle(tile, (x, y), (x + w, y + h), (0, 255, 255), 2)
        lvls = [r[1] for r in rows if r[0] == c]
        lvl = "FAIL" if "FAIL" in lvls else "WARN" if "WARN" in lvls else "PASS"
        col = {"FAIL": (0, 0, 255), "WARN": (0, 200, 255), "PASS": (0, 200, 0)}[lvl]
        cv2.rectangle(tile, (0, 0), (639, 359), col, 6)
        cv2.putText(tile, f"{c}: {lvl}", (14, 40), 0, 1.1, col, 3)
        tiles.append(tile)
    tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def run(seconds: float = 2.0, save_reference: bool = False, studio: bool = True, show: bool = False,
        quiet: bool = False, crop: bool = True) -> bool:
    """Full check. True when no FAIL. Prints a table; saves the contact sheet."""
    frames, rows = capture(seconds)
    ref = None if save_reference else load_reference()
    if save_reference:
        if any(r[1] == "FAIL" for r in rows) or set(frames) != set(CAMS):
            rows.append(("reference", "FAIL", "not saved: a camera failed to read"))
        else:
            REF.mkdir(parents=True, exist_ok=True)
            meta = {"saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            for c, img in frames.items():
                cv2.imwrite(str(REF / f"{c}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                meta[c] = stats(img)
            (REF / "reference.json").write_text(json.dumps(meta, indent=1))
            rows.append(("reference", "INFO", f"saved to {REF}"))
            ref = load_reference()
    elif ref is None:
        rows.append(("reference", "WARN", "no reference yet: run with --save-reference when the scene is right "
                                          "(moved / blurred checks skipped)"))
    else:
        rows.append(("reference", "INFO", f"comparing with the reference of {ref['saved']}"))
    rows += check_frames(frames, ref, crop)
    if studio:
        rows += studio_rows()
    ok = not any(r[1] == "FAIL" for r in rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    img = sheet(frames, rows)
    cv2.imwrite(str(path), img)
    if not quiet or not ok:
        for who, lvl, msg in rows:
            print(f"  {lvl:4} {who:9} {msg}", flush=True)
    print(f"camera check: {'PASS' if ok else 'FAIL'} (sheet {path})", flush=True)
    if show:
        cv2.namedWindow("camera check", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("camera check", 960, 540)
        cv2.imshow("camera check", img)
        print("any key in the window to close", flush=True)
        cv2.waitKey(0)
        cv2.destroyWindow("camera check")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-reference", action="store_true", help="bless the current view as the reference")
    ap.add_argument("--seconds", type=float, default=2.0, help="read time per camera")
    ap.add_argument("--no-studio", action="store_true", help="skip the Studio checks")
    ap.add_argument("--show", action="store_true", help="show the contact sheet in a window")
    ap.add_argument("--no-crop", action="store_true",
                    help="skip the inspection-crop test (arm at the start pose is in front of the wall)")
    args = ap.parse_args()
    sys.exit(0 if run(args.seconds, args.save_reference, not args.no_studio, args.show, crop=not args.no_crop) else 1)


if __name__ == "__main__":
    main()
