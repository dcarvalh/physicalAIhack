"""Tiny helpers the sort loop calls so the dashboard can show it live. Standard library only.

    from dashboard.emit import state, brick, frame
    state("PRESENT", brick=3)                      # light up a state-machine box
    brick(3, "bad", plate="blue", truth="bad", cycle_s=21.4, retries=0, reinspections=1)
    frame(jpeg_bytes)                              # latest camera frame (JPEG bytes), optional
    sim_frame(jpeg_bytes)                          # latest Isaac Sim render, optional
    joints(robot.get_observation())                # arm joints for the 3D twin (throttled to 10 Hz)
    CameraFeed(robot.cameras).start()              # live overhead + wrist frames, own thread (see below)

Everything goes to runs/dashboard/ (gitignored): events.jsonl and live.jpg.
Inspection verdicts are read straight from runs/inspect/decisions.jsonl (vision.inspector logs them).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("DASHBOARD_DIR", ROOT / "runs" / "dashboard"))
STATES = ["HOME", "PRESENT", "FREEZE", "INSPECT", "UNROTATE", "PLACE", "RETURN"]


def _write(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"t": round(time.time(), 3), **rec}
    with open(OUT / "events.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def state(name: str, brick: int | str | None = None, note: str = "") -> None:
    """Current state of the sort loop (one of STATES, or ERROR / STOP / DONE)."""
    _write({"type": "state", "state": name.upper(), "brick": brick, "note": note})


def brick(brick: int | str, verdict: str, plate: str = "", truth: str | None = None,
          cycle_s: float | None = None, retries: int = 0, reinspections: int = 0,
          policy_ms: float | None = None) -> None:
    """One finished brick. truth = the real label if you know it (good/bad); it drives the accuracy tile."""
    _write({"type": "brick", "brick": brick, "verdict": verdict, "plate": plate, "truth": truth,
            "cycle_s": cycle_s, "retries": retries, "reinspections": reinspections, "policy_ms": policy_ms})


def log(text: str) -> None:
    _write({"type": "log", "text": text})


def _jpeg(name: str, jpeg: bytes) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.tmp"
    tmp.write_bytes(jpeg)
    tmp.replace(OUT / name)


def frame(jpeg: bytes) -> None:
    """Latest camera frame as JPEG bytes (e.g. cv2.imencode('.jpg', bgr)[1].tobytes()). Atomic replace."""
    _jpeg("live.jpg", jpeg)


_last_joints = 0.0


def joints(values: dict, every_s: float = 0.1) -> None:
    """Arm joint positions for the 3D twin, LeRobot normalized units ({"shoulder_pan": .., ..., "gripper": ..},
    ".pos" suffixes are fine). Cheap to call every control tick: writes at most every_s seconds."""
    global _last_joints
    now = time.time()
    if now - _last_joints < every_s:
        return
    _last_joints = now
    vals = {k.removesuffix(".pos"): round(float(v), 2) for k, v in values.items()}
    _jpeg("joints.json", json.dumps({"t": round(now, 3), "values": vals}).encode())


def sim_frame(jpeg: bytes) -> None:
    """Latest Isaac Sim render as JPEG bytes, shown picture-in-picture as the digital twin."""
    _jpeg("sim.jpg", jpeg)


class CameraFeed:
    """Live camera panel during the whole run, at no cost to the control loop.

        feed = CameraFeed(robot.cameras, main="overhead", inset="wrist").start()
        feed.pause()    # e.g. while the loop emits its own frames (inspection heatmaps)
        feed.resume()
        feed.stop()     # before robot.disconnect()

    A daemon thread peeks the newest frame of each LeRobot camera with read_latest() (the camera's own read
    thread keeps it; this neither waits for a frame nor takes one away from the policy, and never touches the
    arm's serial bus), shrinks it to `width` px, puts `inset` in the bottom-right corner and writes live.jpg
    every `every_s` seconds (15 fps; the server streams each new file as MJPEG, so the panel follows it). JPEG encoding
    runs in OpenCV with the GIL released, at lowered thread priority: ~2 ms of one core per frame.
    Needs numpy + cv2 (imported here, so the server stays standard library only).
    """

    def __init__(self, cameras: dict, main: str = "overhead", inset: str | None = "wrist",
                 every_s: float = 1 / 15, width: int = 640, quality: int = 70):
        self.cams, self.main, self.inset = cameras, main, inset if inset in cameras else None
        self.every_s, self.width, self.quality = every_s, width, quality
        self.frames = 0
        self._paused = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dashboard-feed", daemon=True)

    def start(self) -> "CameraFeed":
        if self.main in self.cams:
            self._thread.start()
        else:
            print(f"(dashboard feed: no camera {self.main!r} in {list(self.cams)})", flush=True)
        return self

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def compose(self):
        """Newest main frame (BGR, `width` wide) with the inset camera in the corner, or None."""
        import cv2
        img = self.cams[self.main].read_latest(max_age_ms=1000)   # RGB (LeRobot default)
        h, w = img.shape[:2]
        out = cv2.resize(img, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
        if self.inset:
            try:
                sm = self.cams[self.inset].read_latest(max_age_ms=1000)
                iw = self.width // 3
                ih = round(sm.shape[0] * iw / sm.shape[1])
                m = 8
                out[-ih - m:-m, -iw - m:-m] = cv2.resize(sm, (iw, ih), interpolation=cv2.INTER_AREA)
                cv2.rectangle(out, (out.shape[1] - iw - m - 1, out.shape[0] - ih - m - 1),
                              (out.shape[1] - m, out.shape[0] - m), (255, 255, 255), 1)
            except Exception:  # noqa: BLE001  inset camera stalled: main frame alone
                pass
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def _run(self) -> None:
        import cv2
        try:   # Linux nice is per thread: keep the control loop ahead of us
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except Exception:  # noqa: BLE001
            pass
        errors = 0
        while not self._stop.wait(self.every_s):
            if self._paused.is_set():
                continue
            try:
                ok, jpg = cv2.imencode(".jpg", self.compose(), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    frame(jpg.tobytes())
                    self.frames += 1
            except Exception as e:  # noqa: BLE001  stale / not-yet-started camera: try again next tick
                errors += 1
                if errors in (1, 50):
                    print(f"(dashboard feed: {type(e).__name__}: {e})", flush=True)

