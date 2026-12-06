"""Defect detector v5 for the sort loop (opt-in: sort_cycle.py --detector v5). The MVP inspector is not changed.

Same scoring as the offline v5 tools (models/patchcore_v5_tight_grey/tools/v4crop.py + score_pv.py, decision.json):
- crop: a 330 px box centred on the brick (brick found with vision.inspector.brick_mask on the MVP box
  [470,75,440,440] resized to 256), resized to 256, everything outside brick_mask(grow_px=8) grey 128;
- score: mean of the top 1 % anomaly-map values on the brick minus their median;
- threshold: per wrist angle, the nearest of decision.json "per_view_thresholds" (-97/-33/+32/+97 deg).

Device: on NPU/GPU the model is SPLIT (SplitPatchCore): the backbone runs on that device, the memory-bank
nearest-neighbour search + anomaly map run on the CPU in FP32. The whole model on the NPU (FP16) scrambles the
v5 score (6 Dec: 11/20 loop views flipped good/bad, every view ~0.7-0.9); the split gives 0 flips on 344
saved loop views, max |score diff| 0.0012 vs the full CPU model, ~40 ms/view.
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
from vision.inspector import Inspection, Inspector, add_unclamped_outputs, brick_mask

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "patchcore_v5_tight_grey"
BOX = (470, 75, 440, 440)   # the MVP inspection box: only used to find the brick
SIZE = 256
SIDE = 330
GREY = 128


class SplitPatchCore:
    """Anomalib PatchCore export cut at the backbone's feature Concat: backbone on `device`, the rest
    (memory-bank distance, anomaly map, score, *_raw outputs) on the CPU in FP32. Callable like the compiled
    model Inspector._patchcore uses: split([tensor]) -> outputs with the same tensor names."""

    def __init__(self, core, xml: Path, device: str, size: int):
        import openvino as ov

        def load():
            m = core.read_model(str(xml))
            m.reshape({m.inputs[0]: [1, 3, size, size]})
            return m

        head = load()
        c = self.feature_concat(head)
        head = ov.Model([c.output(0)], head.get_parameters(), "patchcore_backbone")
        tail = load()
        add_unclamped_outputs(tail)
        c = self.feature_concat(tail)
        feats = ov.opset13.parameter(c.get_output_shape(0), ov.Type.f32, name="features")
        for t in list(c.output(0).get_target_inputs()):
            t.replace_source_output(feats.output(0))
        tail = ov.Model(tail.get_results(), [feats], "patchcore_tail")
        cfg = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(Path(xml).parent / "cache")}
        self.head = core.compile_model(head, device, cfg)
        self.tail = core.compile_model(tail, "CPU", {"PERFORMANCE_HINT": "LATENCY"})

    @staticmethod
    def feature_concat(model):
        """The Concat that builds the patch features: walk up from a MatMul against the memory bank. The bank
        feeds two MatMuls (patch distances, and a score-only one fed back from the bank itself) in no set order,
        so try each and keep the walk that reaches a Concat."""
        bank = max((o for o in model.get_ordered_ops() if o.get_type_name() == "Constant" and len(o.shape) == 2),
                   key=lambda o: o.shape[0])
        for t in bank.output(0).get_target_inputs():
            if t.get_node().get_type_name() != "MatMul":
                continue
            for v in t.get_node().input_values():
                n = v.get_node()
                if n.get_friendly_name() == bank.get_friendly_name():
                    continue
                while n.get_type_name() != "Concat" and n.get_input_size() > 0:
                    n = n.input_value(0).get_node()
                if n.get_type_name() == "Concat":
                    return n
        raise RuntimeError("no feature Concat found above the memory bank MatMul")

    def __call__(self, inputs):
        return self.tail([self.head(inputs)[0]])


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

    def __init__(self, model_dir: Path = MODEL, device: str | None = None):
        """device: OpenVINO device; None = vision.toml [models] device (NPU), like the MVP inspector.
        Falls back to CPU if the device is missing or the compile fails (see self.inner.devices)."""
        self.model_dir = Path(model_dir)
        dec = json.loads((self.model_dir / "decision.json").read_text())
        self.per_view = {int(k): float(v) for k, v in dec["per_view_thresholds"].items()}
        cfg = copy.deepcopy(vconfig.load())   # MVP vision.toml is only read; the copy is changed
        device = device or cfg["models"]["device"]
        # the inner Inspector always compiles the full model on the CPU (the reference and the fallback)
        cfg["models"].update(patchcore=str(self.model_dir), classifier="", device="CPU")
        cfg["decision"].update(score="brick", brick_uncertain_band=0.0)
        self.cfg, self.size, self.last_mask = cfg, SIZE, None
        self.inner = Inspector(cfg)
        if device.upper() != "CPU":
            import openvino as ov
            core = ov.Core()
            if not any(d.startswith(device) for d in core.available_devices):
                print(f"v5: device {device} not available ({core.available_devices}); using CPU", flush=True)
            else:
                cpu_model = self.inner.patchcore
                try:
                    split = SplitPatchCore(core, self.model_dir / "model.xml", device, SIZE)
                    blank = np.zeros((SIZE, SIZE, 3), np.uint8)
                    full = self.inner._patchcore(blank)[0]
                    self.inner.patchcore = split
                    for _ in range(2):   # warm-up (first NPU inference pays one-off setup)
                        got = self.inner._patchcore(blank)[0]
                    if not np.isclose(got, full, rtol=1e-2, atol=1e-2):
                        raise RuntimeError(f"split score {got:.4f} != CPU {full:.4f} on a blank frame")
                    self.inner.devices = {"patchcore": f"{device} backbone + CPU search"}
                except Exception as e:  # noqa: BLE001  any compile/graph problem -> stay on the full CPU model
                    self.inner.patchcore = cpu_model
                    print(f"v5: {device} split failed ({e}); using CPU", flush=True)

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
            # no brick: kind "v5-nobrick"; sort_cycle.inspect() calls the try an empty pick (-> pick again) when
            # EVERY view is like this. One blank view alone stays "good" so it can't send a brick to blue.
            return rgb, Inspection("good", "good", 0.0, thr, {}, "v5: no brick found in the view",
                                   {"patchcore": ms, "classifier": 0.0}, self.inner.devices, kind="v5-nobrick",
                                   image_score=image), amap
        a = cv2.resize(np.asarray(amap, np.float32).squeeze(), m.shape[::-1])[m]
        score = float(np.sort(a)[-max(1, a.size // 100):].mean() - np.median(a))
        outcome = "bad" if score >= thr else "good"
        reason = f"v5 per-view: {score:.3f} {'>=' if outcome == 'bad' else '<'} {thr:.3f} at roll {roll:+.0f}"
        return rgb, Inspection(outcome, outcome, score, thr, {}, reason, {"patchcore": ms, "classifier": 0.0},
                               self.inner.devices, kind="v5", image_score=image), amap
