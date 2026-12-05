"""DETECT: Anomalib PatchCore (anything unusual + heatmap) and a YOLO classifier (good / defect type), on OpenVINO.

Plug into the classic sorter: in station.toml set  inspector = "vision.inspector:inspect".

Decision rule (adapted from Ahmed Berrada's brick-sorter, MIT licence,
https://github.com/Ahmed-Berrada/brick-sorter/blob/main/brick_sorter/inspector.py):
    PatchCore anomalous + classifier says a defect class (confident) -> bad
    PatchCore normal    + classifier says good (confident)           -> good
    score inside the uncertainty band, classifier unsure, or the two disagree -> uncertain
Without a classifier: anomalous -> bad, normal -> good (uncertain only inside the band).
The classic sorter has no re-inspect step yet, so "uncertain" maps to [decision] uncertain_route (default "bad").
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig
from .crop import inspection_crop

log = logging.getLogger(__name__)


@dataclass
class Inspection:
    outcome: str  # good | bad | uncertain
    route: str  # what inspect() returns to the sorter
    score: float  # mean of the score the decision used ([decision] score: "brick" or "image")
    threshold: float
    probabilities: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    latency_ms: dict[str, float] = field(default_factory=dict)
    device: dict[str, str] = field(default_factory=dict)
    box: tuple[int, int, int, int] | None = None
    kind: str = "image"  # which score decided: "brick" (map max on the brick) or "image" (whole-crop score)
    image_score: float | None = None  # whole-crop PatchCore score, NOT clipped to 0..1 (mean over crops)

    def record(self) -> dict:
        d = asdict(self)
        d["score"] = round(d["score"], 6)
        if d["image_score"] is not None:
            d["image_score"] = round(d["image_score"], 4)
        d["probabilities"] = {k: round(v, 3) for k, v in d["probabilities"].items()}
        d["latency_ms"] = {k: round(v, 2) for k, v in d["latency_ms"].items()}
        return d


def decide(score: float, threshold: float, band: float, probs: dict[str, float] | None,
           dc: dict) -> tuple[str, str]:
    """Pure decision logic; returns (good|bad|uncertain, reason)."""
    anomalous = score >= threshold
    if band > 0 and abs(score - threshold) < band:
        return "uncertain", f"anomaly score {score:.3f} within {band} of threshold {threshold:.3f}"
    if not probs:
        return ("bad", "anomalous (no classifier)") if anomalous else ("good", "normal (no classifier)")
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    (label, conf), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
    if conf < dc["min_confidence"] or conf - second < dc["min_margin"]:
        return "uncertain", f"classifier unsure ({label} {conf:.2f}, margin {conf - second:.2f})"
    is_defect = label in dc["defect_classes"]
    if anomalous and is_defect:
        return "bad", f"anomalous and classifier says {label} ({conf:.2f})"
    if not anomalous and label == dc["good_class"]:
        return "good", f"normal and classifier says {label} ({conf:.2f})"
    return "uncertain", f"PatchCore {'anomalous' if anomalous else 'normal'} but classifier says {label} ({conf:.2f})"


def add_unclamped_outputs(model) -> None:
    """Anomalib's export ends pred_score and anomaly_map in Clamp(0, 1) after a min-max normalisation, so every
    clear case reads 0 or 1. Expose the value before the clamp as '<name>_raw' (same scale, just not clipped)."""
    for out in list(model.outputs):
        names = out.get_names()
        node = out.get_node()
        if node.get_type_name() == "Result":
            node = node.input_value(0).get_node()
        for name in ("pred_score", "anomaly_map"):
            if name in names and node.get_type_name() == "Clamp":
                pre = node.input_value(0)
                pre.get_tensor().add_names({f"{name}_raw"})
                model.add_outputs([pre])


def compile_static(core, xml: Path, device: str, size: int, unclamped: bool = False):
    """Compile with a fixed 1x3xSxS input (the NPU needs static shapes). Falls back to CPU."""
    model = core.read_model(str(xml))
    if unclamped:
        add_unclamped_outputs(model)
    model.reshape({model.inputs[0]: [1, 3, size, size]})
    if not any(d.startswith(device) for d in core.available_devices):
        log.warning("OpenVINO device %s not available (%s); using CPU", device, core.available_devices)
        device = "CPU"
    cfg = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(xml.parent / "cache")}
    try:
        return core.compile_model(model, device, cfg), device
    except Exception as e:  # noqa: BLE001  e.g. an op the NPU compiler rejects
        if device == "CPU":
            raise
        log.warning("compile on %s failed (%s); using CPU", device, e)
        return core.compile_model(model, "CPU", cfg), "CPU"


def to_tensor(rgb: np.ndarray, size: int) -> np.ndarray:
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def brick_mask(rgb: np.ndarray, grow_px: int = 4) -> np.ndarray | None:
    """Where the brick is in a crop: convex hull of the largest saturated blob, grown by grow_px.

    The bricks are saturated (red, orange, yellow, pink, light yellow); the wall, the white gripper and the black
    camera board are not. The hull keeps a dark mark on the brick and the fingertip in front of it, and leaves out
    the rest of the gripper, where the anomaly map lit up at run time (5 Dec: all good bricks called defect).
    None if no blob of a brick's size is found."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 70) & (hsv[..., 2] > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < 0.02 * m.size:   # a brick fills 9-23% of the crop
        return None
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(m)
    cv2.drawContours(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], -1, 1, -1)
    if grow_px:
        hull = cv2.dilate(hull, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8))
    return hull.astype(bool)


def brick_score(amap: np.ndarray | None, mask: np.ndarray | None) -> float | None:
    """Highest anomaly-map value on the brick (map resized to the mask). None without a map or a mask."""
    if amap is None or mask is None:
        return None
    a = np.asarray(amap, np.float32).squeeze()
    if a.shape != mask.shape:
        a = cv2.resize(a, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return float(a[mask].max())


def overlay(rgb: np.ndarray, amap: np.ndarray | None, mask: np.ndarray | None = None) -> np.ndarray:
    """BGR image of the crop with the anomaly map on top (for logs and the demo); green outline = brick mask."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if amap is None:
        return bgr
    a = np.asarray(amap, np.float32).squeeze()
    a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6)
    heat = cv2.applyColorMap((cv2.resize(a, bgr.shape[1::-1]) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)
    if mask is not None:
        m = cv2.resize(mask.astype(np.uint8), bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    return out


class Inspector:
    def __init__(self, cfg: dict | None = None, core=None):
        self.cfg = cfg or vconfig.load()
        m, d = self.cfg["models"], self.cfg["decision"]
        self.size = int(self.cfg["crop"]["size"])
        self.threshold, self.band = float(d["threshold"]), float(d["uncertain_band"])
        self.kind = d.get("score", "image")
        self.brick_threshold = float(d.get("brick_threshold", 0.65))
        self.brick_band = float(d.get("brick_uncertain_band", 0.0))
        pc_dir = vconfig.path(m["patchcore"])
        meta = pc_dir / "metadata.json"
        if meta.exists():  # threshold calibrated by train_patchcore / calibrate
            md = json.loads(meta.read_text())
            self.threshold = float(md.get("threshold", self.threshold))
            self.band = float(md.get("uncertain_band", self.band))
            self.brick_threshold = float(md.get("brick_threshold", self.brick_threshold))
            self.brick_band = float(md.get("brick_uncertain_band", self.brick_band))
        if core is None:
            import openvino as ov
            core = ov.Core()
        self.patchcore, pc_dev = compile_static(core, pc_dir / "model.xml", m["device"], self.size, unclamped=True)
        self.devices = {"patchcore": pc_dev}
        self.classifier, self.classes = None, []
        if m.get("classifier"):
            cdir = vconfig.path(m["classifier"])
            if (cdir / "classifier.json").exists():
                cm = json.loads((cdir / "classifier.json").read_text())
                self.classes = list(cm["classes"])
                self.cls_size = int(cm.get("input_size", self.size))
                self.classifier, self.devices["classifier"] = compile_static(
                    core, cdir / cm.get("model", "model.xml"), m["device"], self.cls_size)
            else:
                log.warning("no classifier at %s; PatchCore only", cdir)
        # Warm-up: the first inference on NPU/GPU pays one-off setup (5 Dec loop: first view 138-149 ms, then ~62).
        t = time.perf_counter()
        blank = np.zeros((self.size, self.size, 3), np.uint8)
        for _ in range(2):
            self._patchcore(blank)
        if self.classifier is not None:
            self._classify(np.zeros((self.cls_size, self.cls_size, 3), np.uint8))
        log.info("inspector warm-up %.0f ms", (time.perf_counter() - t) * 1e3)
        log.info("inspector ready: %s, %s score, threshold %.4f (brick %.4f), classes %s", self.devices, self.kind,
                 self.threshold, self.brick_threshold, self.classes)

    def _patchcore(self, rgb: np.ndarray) -> tuple[float, np.ndarray | None]:
        """(whole-crop score, anomaly map), both before the 0..1 clamp when the model has one."""
        out = self.patchcore([to_tensor(rgb, self.size)])
        vals = {n: v for port, v in out.items() for n in port.get_names()}
        key = next((k for k in ("pred_score_raw", "pred_score") if k in vals), None)
        v = vals[key] if key else next(iter(out.values()))  # unnamed outputs: first is the score
        amap = vals.get("anomaly_map_raw", vals.get("anomaly_map"))
        return float(np.asarray(v).reshape(-1)[0]), amap

    def _classify(self, rgb: np.ndarray) -> np.ndarray:
        p = np.asarray(self.classifier([to_tensor(rgb, self.cls_size)])[0], np.float64).reshape(-1)
        if p.min() < 0 or abs(p.sum() - 1) > 1e-3:  # logits -> softmax
            p = np.exp(p - p.max())
            p /= p.sum()
        return p

    def run(self, crops: list[np.ndarray]) -> tuple[Inspection, np.ndarray | None]:
        """Score the crops; returns the inspection and the last crop's anomaly map. self.last_mask = its brick mask."""
        t0 = time.perf_counter()
        scores, maps = zip(*(self._patchcore(c) for c in crops))
        t1 = time.perf_counter()
        probs = None
        if self.classifier is not None:
            probs = dict(zip(self.classes, map(float, np.mean([self._classify(c) for c in crops], axis=0))))
        t2 = time.perf_counter()
        image = float(np.mean(scores))
        masks = [brick_mask(cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA)) for c in crops]
        self.last_mask = masks[-1]
        kind, score, thr, band, note = "image", image, self.threshold, self.band, ""
        if self.kind == "brick":
            bs = [brick_score(a, mk) for a, mk in zip(maps, masks)]
            if all(b is not None for b in bs):
                kind, score, thr, band = "brick", float(np.mean(bs)), self.brick_threshold, self.brick_band
            else:
                note = " (no brick found in the crop: whole-crop score)"
        outcome, reason = decide(score, thr, band, probs, self.cfg["decision"])
        route = self.cfg["decision"]["uncertain_route"] if outcome == "uncertain" else outcome
        n = len(crops)
        lat = {"patchcore": (t1 - t0) * 1e3 / n, "classifier": (t2 - t1) * 1e3 / n}
        return Inspection(outcome, route, score, thr, probs or {}, reason + note, lat, self.devices,
                          kind=kind, image_score=image), maps[-1]


_INSPECTOR: Inspector | None = None


def _log(ins: Inspection, crop_rgb: np.ndarray, amap, name: str, cfg: dict, mask=None) -> None:
    lc = cfg.get("log", {})
    if not lc.get("dir"):
        return
    out = vconfig.path(lc["dir"])
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    rec = {"time": stamp, "brick": name, **ins.record()}
    if lc.get("save_heatmaps", True):
        img = out / f"{stamp}-{name}-{ins.outcome}.jpg"
        cv2.imwrite(str(img), overlay(crop_rgb, amap, mask))
        rec["image"] = img.name
    with open(out / "decisions.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def inspect(brick, inspection_frame, wrist_frame=None) -> str:
    """Hook for classic.task.sort: returns a routes key ("good" or "bad")."""
    global _INSPECTOR
    if _INSPECTOR is None:
        _INSPECTOR = Inspector()
    cfg = _INSPECTOR.cfg
    crop, box = inspection_crop(inspection_frame, cfg)
    ins, amap = _INSPECTOR.run([crop])
    ins.box = box
    name = getattr(brick, "name", str(brick))
    log.info("%s: %s (%s) score %.4f, %s", name, ins.route, ins.reason, ins.score, ins.latency_ms)
    print(f"inspect {name}: {ins.outcome} -> {ins.route} | {ins.reason} | "
          f"patchcore {ins.latency_ms['patchcore']:.1f} ms, classifier {ins.latency_ms['classifier']:.1f} ms")
    _log(ins, crop, amap, name, cfg, getattr(_INSPECTOR, "last_mask", None))
    return ins.route
