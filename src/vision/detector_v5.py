"""Defect detector v5 for the sort loop (opt-in: sort_cycle.py --detector v5). The MVP inspector is not changed.

Same scoring as the offline v5 tools (models/patchcore_v5_tight_grey/tools/v4crop.py + score_pv.py, decision.json):
- crop: a 330 px box centred on the brick (brick found with vision.inspector.brick_mask on the MVP box
  [470,75,440,440] resized to 256), resized to 256, everything outside brick_mask(grow_px=8) grey 128;
- score: mean of the top 1 % anomaly-map values on the brick minus their median;
- threshold: per wrist angle, the nearest of decision.json "per_view_thresholds" (-97/-33/+32/+97 deg).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vision import config as vconfig
from vision.crop import cut
from vision.inspector import Inspection, Inspector, brick_mask

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "patchcore_v5_tight_grey"
BOX = (470, 75, 440, 440)   # the MVP inspection box: only used to find the brick
SIZE = 256
SIDE = 330
GREY = 128


def locate(bgr: np.ndarray):
    """Brick bbox (x, y, w, h) in full-frame pixels, or None (as v4crop.locate)."""
    x0, y0, s, _ = BOX
    m = brick_mask(cv2.cvtColor(cut(bgr, BOX, SIZE), cv2.COLOR_BGR2RGB))
    if m is None:
        return None
    ys, xs = np.nonzero(m)
    k = s / SIZE
    return x0 + xs.min() * k, y0 + ys.min() * k, (xs.max() - xs.min() + 1) * k, (ys.max() - ys.min() + 1) * k


def tight(bgr: np.ndarray, side: int = SIDE, grow: int = 8) -> tuple[np.ndarray, bool]:
    """RGB SIZE x SIZE crop centred on the brick, background grey (as v4crop.tight(bgr, 330, True))."""
    b = locate(bgr)
    cx, cy = (BOX[0] + BOX[2] / 2, BOX[1] + BOX[3] / 2) if b is None else (b[0] + b[2] / 2, b[1] + b[3] / 2)
    rgb = cv2.cvtColor(cut(bgr, (int(round(cx - side / 2)), int(round(cy - side / 2)), side, side), SIZE),
                       cv2.COLOR_BGR2RGB)
    if b is not None:
        m = brick_mask(rgb, grow_px=grow)
        if m is not None:
            rgb = rgb.copy()
            rgb[~m] = GREY
    return rgb, b is not None


class V5Inspector:
    """Duck-types the Inspector the sort loop uses: .size, .cfg, .last_mask, plus run_frame(bgr, roll)."""

    def __init__(self, model_dir: Path = MODEL, device: str = "CPU"):
        self.model_dir = Path(model_dir)
        dec = json.loads((self.model_dir / "decision.json").read_text())
        self.per_view = {int(k): float(v) for k, v in dec["per_view_thresholds"].items()}
        cfg = copy.deepcopy(vconfig.load())   # MVP vision.toml is only read; the copy is changed
        cfg["models"].update(patchcore=str(self.model_dir), classifier="", device=device)
        cfg["decision"].update(score="brick", brick_uncertain_band=0.0)
        self.cfg, self.size, self.last_mask = cfg, SIZE, None
        self.inner = Inspector(cfg)

    def threshold(self, roll: float) -> float:
        return self.per_view[min(self.per_view, key=lambda a: abs(a - roll))]

    def run_frame(self, bgr: np.ndarray, roll: float) -> tuple[np.ndarray, Inspection, np.ndarray | None]:
        """Score one full side frame (BGR) taken at wrist roll `roll`. Returns (crop RGB, inspection, map)."""
        t0 = time.perf_counter()
        rgb, found = tight(bgr)
        image, amap = self.inner._patchcore(rgb)
        ms = (time.perf_counter() - t0) * 1e3
        m = brick_mask(rgb) if found else None
        self.last_mask = m
        thr = self.threshold(roll)
        if m is None or amap is None or not m.any():
            # no brick: the loop's own drop check (find_brick) decides; don't send an empty view to blue
            return rgb, Inspection("good", "good", 0.0, thr, {}, "v5: no brick found in the view",
                                   {"patchcore": ms, "classifier": 0.0}, self.inner.devices, kind="v5",
                                   image_score=image), amap
        a = cv2.resize(np.asarray(amap, np.float32).squeeze(), m.shape[::-1])[m]
        score = float(np.sort(a)[-max(1, a.size // 100):].mean() - np.median(a))
        outcome = "bad" if score >= thr else "good"
        reason = f"v5 per-view: {score:.3f} {'>=' if outcome == 'bad' else '<'} {thr:.3f} at roll {roll:+.0f}"
        return rgb, Inspection(outcome, outcome, score, thr, {}, reason, {"patchcore": ms, "classifier": 0.0},
                               self.inner.devices, kind="v5", image_score=image), amap
