"""Set the PatchCore threshold from held-out REAL crops, measure the combined rule, write metadata.json.

    python -m vision.calibrate [--patchcore models/patchcore] [--test data/patchcore/test] [--device CPU]

Runs the exported OpenVINO model (what the robot runs), not the PyTorch one, so INT8/FP16 score shifts
are included. Threshold = midpoint of the gap between the highest good and lowest marked score when they
separate, else the score with the best balanced accuracy. Uncertainty band = a quarter of the gap (min 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig
from .inspector import brick_mask, brick_score, compile_static, decide, to_tensor


def read_rgb(p: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def pick_threshold(good: np.ndarray, bad: np.ndarray) -> tuple[float, float, str]:
    if len(bad) == 0:
        thr = float(good.max() + 0.1 * (good.max() - good.min() + 1e-6))
        return thr, 0.0, "no marked crops: threshold just above the highest good score (a guess)"
    if good.max() < bad.min():
        gap = float(bad.min() - good.max())
        return float(good.max() + gap / 2), gap / 4, f"separable, gap {gap:.4f}"
    cands = np.unique(np.concatenate([good, bad]))
    bal = [((good < t).mean() + (bad >= t).mean()) / 2 for t in cands]
    t = float(cands[int(np.argmax(bal))])
    return t, 0.0, f"overlapping scores, best balanced accuracy {max(bal):.3f}"


def calibrate(pc_dir: Path, test: Path, device: str = "CPU", cfg: dict | None = None) -> dict:
    import openvino as ov

    cfg = cfg or vconfig.load()
    size = int(cfg["crop"]["size"])
    core = ov.Core()
    pc, dev = compile_static(core, pc_dir / "model.xml", device, size, unclamped=True)

    def score(p):
        """(whole-crop score, brick score), both unclipped; brick score NaN if no brick is found."""
        rgb = cv2.resize(read_rgb(p), (size, size), interpolation=cv2.INTER_AREA)
        out = pc([to_tensor(rgb, size)])
        vals = {n: v for port, v in out.items() for n in port.get_names()}
        v = vals.get("pred_score_raw", vals.get("pred_score", next(iter(out.values()))))
        bs = brick_score(vals.get("anomaly_map_raw", vals.get("anomaly_map")), brick_mask(rgb))
        return float(np.asarray(v).reshape(-1)[0]), np.nan if bs is None else bs

    goods = sorted((test / "good").glob("*.png"))
    bads = sorted((test / "marked").glob("*.png"))
    gs = np.array([score(p) for p in goods]).reshape(-1, 2)
    bs = np.array([score(p) for p in bads]).reshape(-1, 2)
    g, b = gs[:, 0], bs[:, 0]
    if len(g) == 0:
        raise SystemExit(f"No held-out good crops in {test / 'good'}")
    thr, band, why = pick_threshold(g, b)
    gb, bb = gs[:, 1][~np.isnan(gs[:, 1])], bs[:, 1][~np.isnan(bs[:, 1])]
    bthr, bband, bwhy = pick_threshold(gb, bb)
    md = {"threshold": thr, "uncertain_band": band, "input_size": size, "device_calibrated": dev,
          "n_good": len(g), "n_marked": len(b), "good_scores": [float(g.min()), float(g.max())],
          "marked_scores": [float(b.min()), float(b.max())] if len(b) else None, "note": why,
          "brick_threshold": bthr, "brick_uncertain_band": bband, "brick_note": bwhy,
          "brick_good_scores": [float(gb.min()), float(gb.max())] if len(gb) else None,
          "brick_marked_scores": [float(bb.min()), float(bb.max())] if len(bb) else None,
          "no_brick_found": int(np.isnan(gs[:, 1]).sum() + np.isnan(bs[:, 1]).sum())}
    (pc_dir / "metadata.json").write_text(json.dumps(md, indent=2))
    print(f"PatchCore on {dev}: good {g.min():.4f}..{g.max():.4f}, "
          f"marked {(f'{b.min():.4f}..{b.max():.4f}' if len(b) else 'none')}")
    print(f"threshold {thr:.4f}, band {band:.4f} ({why}) -> {pc_dir / 'metadata.json'}")
    print(f"PatchCore alone: good kept {(g < thr).mean():.0%}, marked caught "
          f"{((b >= thr).mean() if len(b) else float('nan')):.0%}")
    print(f"brick score: good {gb.min():.4f}..{gb.max():.4f}, marked "
          f"{(f'{bb.min():.4f}..{bb.max():.4f}' if len(bb) else 'none')}; brick_threshold {bthr:.4f} ({bwhy}); "
          f"no brick found in {md['no_brick_found']} crops")

    # combined rule, if a classifier is there
    cdir = vconfig.path(cfg["models"].get("classifier") or "")
    if cfg["models"].get("classifier") and (cdir / "classifier.json").exists():
        cm = json.loads((cdir / "classifier.json").read_text())
        cls, cdev = compile_static(core, cdir / cm.get("model", "model.xml"), device, int(cm.get("input_size", size)))
        dc = cfg["decision"]
        table = {"good": {"good": 0, "bad": 0, "uncertain": 0}, "marked": {"good": 0, "bad": 0, "uncertain": 0}}
        for truth, files, scores in (("good", goods, g), ("marked", bads, b)):
            for p, s in zip(files, scores):
                pr = np.asarray(cls([to_tensor(read_rgb(p), int(cm.get("input_size", size)))])[0]).reshape(-1)
                outcome, _ = decide(s, thr, band, dict(zip(cm["classes"], map(float, pr))), dc)
                table[truth][outcome] += 1
        print("combined rule (rows = truth):", json.dumps(table))
        md["combined"] = table
        (pc_dir / "metadata.json").write_text(json.dumps(md, indent=2))
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patchcore", type=Path, default=vconfig.path("models/patchcore"))
    ap.add_argument("--test", type=Path, default=vconfig.path("data/patchcore/test"))
    ap.add_argument("--device", default="CPU")
    a = ap.parse_args()
    calibrate(a.patchcore, a.test, a.device)


if __name__ == "__main__":
    main()
