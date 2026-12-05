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
    score: float  # mean PatchCore score
    threshold: float
    probabilities: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    latency_ms: dict[str, float] = field(default_factory=dict)
    device: dict[str, str] = field(default_factory=dict)
    box: tuple[int, int, int, int] | None = None

    def record(self) -> dict:
        d = asdict(self)
        d["score"] = round(d["score"], 6)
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


def compile_static(core, xml: Path, device: str, size: int):
    """Compile with a fixed 1x3xSxS input (the NPU needs static shapes). Falls back to CPU."""
    model = core.read_model(str(xml))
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


def overlay(rgb: np.ndarray, amap: np.ndarray | None) -> np.ndarray:
    """BGR image of the crop with the anomaly map on top (for logs and the demo)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if amap is None:
        return bgr
    a = np.asarray(amap, np.float32).squeeze()
    a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6)
    heat = cv2.applyColorMap((cv2.resize(a, bgr.shape[1::-1]) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)


class Inspector:
    def __init__(self, cfg: dict | None = None, core=None):
        self.cfg = cfg or vconfig.load()
        m, d = self.cfg["models"], self.cfg["decision"]
        self.size = int(self.cfg["crop"]["size"])
        self.threshold, self.band = float(d["threshold"]), float(d["uncertain_band"])
        pc_dir = vconfig.path(m["patchcore"])
        meta = pc_dir / "metadata.json"
        if meta.exists():  # threshold calibrated by train_patchcore / calibrate
            md = json.loads(meta.read_text())
            self.threshold = float(md.get("threshold", self.threshold))
            self.band = float(md.get("uncertain_band", self.band))
        if core is None:
            import openvino as ov
            core = ov.Core()
        self.patchcore, pc_dev = compile_static(core, pc_dir / "model.xml", m["device"], self.size)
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
        log.info("inspector ready: %s, threshold %.4f, classes %s", self.devices, self.threshold, self.classes)

    def _patchcore(self, rgb: np.ndarray) -> tuple[float, np.ndarray | None]:
        out = self.patchcore([to_tensor(rgb, self.size)])
        vals = {n: v for port, v in out.items() for n in port.get_names()}
        if "pred_score" in vals:
            score = float(np.asarray(vals["pred_score"]).reshape(-1)[0])
        else:  # unnamed outputs: first is the score
            score = float(np.asarray(next(iter(out.values()))).reshape(-1)[0])
        return score, vals.get("anomaly_map")

    def _classify(self, rgb: np.ndarray) -> np.ndarray:
        p = np.asarray(self.classifier([to_tensor(rgb, self.cls_size)])[0], np.float64).reshape(-1)
        if p.min() < 0 or abs(p.sum() - 1) > 1e-3:  # logits -> softmax
            p = np.exp(p - p.max())
            p /= p.sum()
        return p

    def run(self, crops: list[np.ndarray]) -> tuple[Inspection, np.ndarray | None]:
        t0 = time.perf_counter()
        scores, maps = zip(*(self._patchcore(c) for c in crops))
        t1 = time.perf_counter()
        probs = None
        if self.classifier is not None:
            probs = dict(zip(self.classes, map(float, np.mean([self._classify(c) for c in crops], axis=0))))
        t2 = time.perf_counter()
        score = float(np.mean(scores))
        outcome, reason = decide(score, self.threshold, self.band, probs, self.cfg["decision"])
        route = self.cfg["decision"]["uncertain_route"] if outcome == "uncertain" else outcome
        n = len(crops)
        lat = {"patchcore": (t1 - t0) * 1e3 / n, "classifier": (t2 - t1) * 1e3 / n}
        return Inspection(outcome, route, score, self.threshold, probs or {}, reason, lat, self.devices), maps[-1]


_INSPECTOR: Inspector | None = None


def _log(ins: Inspection, crop_rgb: np.ndarray, amap, name: str, cfg: dict) -> None:
    lc = cfg.get("log", {})
    if not lc.get("dir"):
        return
    out = vconfig.path(lc["dir"])
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    rec = {"time": stamp, "brick": name, **ins.record()}
    if lc.get("save_heatmaps", True):
        img = out / f"{stamp}-{name}-{ins.outcome}.jpg"
        cv2.imwrite(str(img), overlay(crop_rgb, amap))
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
    _log(ins, crop, amap, name, cfg)
    return ins.route
