"""Collect inspection photos from the inspection D415 (full frames, never cropped here).

    python -m vision.collect --serial <D415 serial> [--lock] [--calibration classic/local-cameras.json]

Window keys:  g / m / e  label good / marked / empty    space  save one frame
              b  burst on/off (one frame every --every s, e.g. while wrist_roll turns the brick)
              l  lock exposure + white balance now      q  quit
Without a display (headless OpenCV): --label good --count 60 --every 0.5 saves a burst and exits.

Frames go to data/raw/<label>/<time>.png. The crop box drawn in the preview is the one the inspector will use:
projected from [crop] inspection_xyz through the calibration file, or [crop] box, or --box x y w h.

Camera lock (Ricotta Pi's lesson): auto exposure and white balance react to each brick's colour and to the
gripper, so the same brick looks different between frames and PatchCore flags it. Lock them before collecting
and keep the same lock when the sorter runs (vision.collect.apply_lock, or run this with --lock first:
the values stay in the camera until it is unplugged).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig
from .crop import box_for, cut

LOCK_FILE = "data/camera_lock.json"


class _Frame:  # same fields the crop code reads from classic's Frame
    def __init__(self, rgb, intrinsics, origin, axes):
        self.rgb, self.intrinsics, self.origin, self.axes = rgb, intrinsics, origin, axes


def open_realsense(serial: str | None, width: int, height: int, fps: int):
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    profile = pipe.start(cfg)
    sensor = profile.get_device().first_color_sensor()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return pipe, sensor, (intr.fx, intr.fy, intr.ppx, intr.ppy)


def grab(pipe) -> np.ndarray:
    return np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()


def lock_camera(pipe, sensor, settle_s: float = 2.0) -> dict:
    """Let auto settle, then freeze exposure, gain and white balance at the values it chose. Checks brightness."""
    import pyrealsense2 as rs

    sensor.set_option(rs.option.enable_auto_exposure, 1)
    sensor.set_option(rs.option.enable_auto_white_balance, 1)
    t = time.time()
    while time.time() - t < settle_s:
        auto = grab(pipe)
    vals = {k: float(sensor.get_option(getattr(rs.option, k))) for k in ("exposure", "gain", "white_balance")}
    apply_lock(sensor, vals)
    for _ in range(10):
        locked = grab(pipe)
    vals["brightness_auto"], vals["brightness_locked"] = float(auto.mean()), float(locked.mean())
    if abs(vals["brightness_locked"] - vals["brightness_auto"]) > 12:
        print(f"WARNING: locked image brightness {vals['brightness_locked']:.0f} differs from auto "
              f"{vals['brightness_auto']:.0f}. The camera may report stale values: adjust 'exposure' in "
              f"{LOCK_FILE} and re-run with --lock-file, or add light at the inspection point.")
    return vals


def apply_lock(sensor, vals: dict) -> None:
    import pyrealsense2 as rs

    sensor.set_option(rs.option.enable_auto_exposure, 0)
    sensor.set_option(rs.option.enable_auto_white_balance, 0)
    for k in ("exposure", "gain", "white_balance"):
        if k in vals:
            sensor.set_option(getattr(rs.option, k), vals[k])


def calib_box(calibration: Path, camera: str, cfg: dict):
    # classic calibration: {"version": 1, "cameras": {name: {"parent": "base", "parent_from_camera": 4x4, ...}}}.
    # Assumes robot_xyz = 0 and robot_rpy = 0 (base frame = world), as in classic/station.toml.
    entry = json.loads(calibration.read_text())["cameras"][camera]
    pose = np.array(entry["parent_from_camera"], float).reshape(4, 4)
    return lambda rgb, intr: box_for(_Frame(rgb, tuple(entry["intrinsics"]), pose[:3, 3], pose[:3, :3]),
                                     cfg["crop"]["inspection_xyz"], cfg["crop"]["half_size_m"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", help="inspection D415 serial (default: the only/first RealSense)")
    ap.add_argument("--size", nargs=2, type=int, default=[640, 480], metavar=("W", "H"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", type=Path, default=vconfig.path("data/raw"))
    ap.add_argument("--calibration", type=Path, help="classic calibration JSON (projects inspection_xyz)")
    ap.add_argument("--camera", default="inspection", help="camera name in the calibration file")
    ap.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--lock", action="store_true", help="auto-settle, then lock exposure/white balance")
    ap.add_argument("--lock-file", type=Path, default=vconfig.path(LOCK_FILE))
    ap.add_argument("--label", default="good", choices=["good", "marked", "empty"])
    ap.add_argument("--count", type=int, default=0, help="headless: save this many frames and exit")
    ap.add_argument("--every", type=float, default=0.5, help="burst interval, s")
    a = ap.parse_args()

    cfg = vconfig.load()
    pipe, sensor, intr = open_realsense(a.serial, a.size[0], a.size[1], a.fps)
    try:
        if a.lock:
            vals = lock_camera(pipe, sensor)
            a.lock_file.parent.mkdir(parents=True, exist_ok=True)
            a.lock_file.write_text(json.dumps(vals, indent=2))
            print("locked:", vals, "->", a.lock_file)
        elif a.lock_file.exists():
            apply_lock(sensor, json.loads(a.lock_file.read_text()))
            print("applied lock from", a.lock_file)

        if a.box:
            get_box = lambda rgb, i: tuple(a.box)  # noqa: E731
        elif cfg["crop"].get("box"):
            get_box = lambda rgb, i: tuple(cfg["crop"]["box"])  # noqa: E731
        elif a.calibration:
            get_box = calib_box(a.calibration, a.camera, cfg)
        else:
            get_box = None
            print("No crop box (give --calibration or --box): saving full frames only.")

        label, burst, last, n = a.label, a.count > 0, 0.0, 0

        def save(rgb):
            nonlocal n
            d = a.out / label
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.png"
            cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            n += 1
            print(f"{label}: saved {p.name} ({n} this session)")

        headless = a.count > 0
        while True:
            rgb = grab(pipe)
            if burst and time.time() - last >= a.every:
                save(rgb)
                last = time.time()
                if headless and n >= a.count:
                    break
            if headless:
                continue
            view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if get_box:
                x, y, w, h = get_box(rgb, intr)
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.imshow("crop (what the model sees)", cv2.cvtColor(cut(rgb, (x, y, w, h), cfg["crop"]["size"]),
                                                                      cv2.COLOR_RGB2BGR))
            cv2.putText(view, f"label={label} burst={'on' if burst else 'off'} saved={n}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("inspection camera", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k in (ord("g"), ord("m"), ord("e")):
                label = {"g": "good", "m": "marked", "e": "empty"}[chr(k)]
            elif k == ord(" "):
                save(rgb)
            elif k == ord("b"):
                burst = not burst
            elif k == ord("l"):
                vals = lock_camera(pipe, sensor)
                a.lock_file.parent.mkdir(parents=True, exist_ok=True)
                a.lock_file.write_text(json.dumps(vals, indent=2))
                print("locked:", vals)
    finally:
        pipe.stop()
        if not a.count:
            cv2.destroyAllWindows()
    if get_box:
        box = get_box(rgb, intr)
        (a.out / "crop_box.json").write_text(json.dumps({"box": list(map(int, box))}))
        print("crop box", box, "-> data/raw/crop_box.json (prepare uses it)")


if __name__ == "__main__":
    main()
