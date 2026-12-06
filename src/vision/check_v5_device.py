"""Check detector v5 on NPU/GPU against CPU on saved side frames (no arm). Run before `--detector-device NPU`.

    cd src && python -m vision.check_v5_device ../runs/sort/<run>/frames [more folders] [--devices CPU,NPU,GPU]

Scores every frame (file names from sort_cycle: ..._roll+033.png) with the v5 inspector on each device and prints
per device: compiled device (a failed NPU compile falls back to CPU), ms p50 per view (crop + infer + score),
max |score - CPU score|, and verdict flips vs CPU. Safe to switch only if flips = 0.
"""
from __future__ import annotations

import argparse
import re
import statistics
from pathlib import Path

import cv2

from vision.detector_v5 import V5Inspector

ROLL = re.compile(r"roll([+-]\d+)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path, nargs="+")
    ap.add_argument("--devices", default="CPU,NPU,GPU")
    ap.add_argument("--limit", type=int, default=80)
    a = ap.parse_args()
    files = sorted(f for d in a.frames for f in (d.rglob("*.png") if d.is_dir() else [d]) if ROLL.search(f.name))[:a.limit]
    if not files:
        raise SystemExit("no frames with _roll<deg> in the name")
    imgs = [(f.name, cv2.imread(str(f)), float(ROLL.search(f.name).group(1))) for f in files]
    res = {}
    for dev in a.devices.split(","):
        ins = V5Inspector(device=dev)
        ins.run_frame(imgs[0][1], imgs[0][2])   # warm-up
        out = [ins.run_frame(bgr, r)[1] for _, bgr, r in imgs]
        res[dev] = (ins.inner.devices.get("patchcore"), out)
    base = res.get("CPU", next(iter(res.values())))[1]
    print(f"{len(imgs)} frames")
    print(f"{'asked':6} {'compiled':9} {'ms p50':>7} {'max|dS|':>8} {'flips':>5}")
    for dev, (got, out) in res.items():
        ms = statistics.median(i.latency_ms["patchcore"] for i in out)
        d = max(abs(i.score - b.score) for i, b in zip(out, base))
        flips = [n for (n, _, _), i, b in zip(imgs, out, base) if i.outcome != b.outcome]
        print(f"{dev:6} {str(got):9} {ms:7.1f} {d:8.4f} {len(flips):5}")
        for n in flips[:10]:
            print(f"   flip: {n}")
    margins = sorted(abs(b.score - b.threshold) for b in base)
    print(f"closest CPU score to its threshold: {margins[0]:.4f}")


if __name__ == "__main__":
    main()
