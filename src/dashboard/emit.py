"""Tiny helpers the sort loop calls so the dashboard can show it live. Standard library only.

    from dashboard.emit import state, brick, frame
    state("PRESENT", brick=3)                      # light up a state-machine box
    brick(3, "bad", plate="blue", truth="bad", cycle_s=21.4, retries=0, reinspections=1)
    frame(jpeg_bytes)                              # latest camera frame (JPEG bytes), optional
    sim_frame(jpeg_bytes)                          # latest Isaac Sim render, optional
    joints(robot.get_observation())                # arm joints for the 3D twin (throttled to 10 Hz)

Everything goes to runs/dashboard/ (gitignored): events.jsonl and live.jpg.
Inspection verdicts are read straight from runs/inspect/decisions.jsonl (vision.inspector logs them).
"""
from __future__ import annotations

import json
import os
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
