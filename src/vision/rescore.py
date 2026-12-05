"""Re-score saved inspection frames offline (no arm): brick score + whole-crop score per view, and a contact sheet.

    python -m vision.rescore runs/sort/<time>/frames [--box 470 75 440 440] [--device CPU] [--sheet out.jpg]

Takes full 1280x720 side frames (what sort_cycle.py saves in frames/, or data/raw/{good,marked}) or crops that are
already square. Use it to check a new threshold or model on the frames of a real run before running the arm again.
Prints one line per frame and the verdict per brick (b001_..., worst view decides, as sort_cycle).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig
from .crop import cut
from .inspector import Inspector, overlay

IMG = (".png", ".jpg", ".jpeg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", type=Path, nargs="+", help="folders or image files")
    ap.add_argument("--box", nargs=4, type=int, default=None, help="crop box; default poses.json's inspection crop")
    ap.add_argument("--device", default=None, help="OpenVINO device (default: vision.toml)")
    ap.add_argument("--sheet", type=Path, default=None, help="contact sheet JPEG (heatmap + brick mask per view)")
    a = ap.parse_args()

    box = a.box or json.loads((vconfig.ROOT / "src/vla/poses.json").read_text())["inspection_crop_xywh_1280x720"]
    cfg = vconfig.load()
    cfg["log"] = {"dir": ""}
    if a.device:
        cfg["models"]["device"] = a.device
    ins = Inspector(cfg)
    print(f"PatchCore on {ins.devices['patchcore']}, {ins.kind} score, threshold "
          f"{ins.brick_threshold if ins.kind == 'brick' else ins.threshold:.3f}; crop {box}")

    files = [f for p in a.frames for f in (sorted(p.iterdir()) if p.is_dir() else [p]) if f.suffix.lower() in IMG]
    tiles, bricks = [], {}
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        crop = cut(rgb, box, ins.size) if rgb.shape[0] != rgb.shape[1] else cv2.resize(rgb, (ins.size, ins.size))
        r, amap = ins.run([crop])
        print(f"{f.name:48s} {r.outcome:9s} {r.kind} {r.score:6.3f}  (whole crop {r.image_score:6.2f})")
        m = re.search(r"b(\d{3})_v\d+", f.name)
        if m:
            bricks.setdefault(m.group(1), []).append(r.outcome)
        if a.sheet:
            t = overlay(crop, amap, ins.last_mask)
            cv2.putText(t, f"{r.outcome} {r.score:.2f}", (4, 18), 0, 0.55, (255, 255, 255), 2)
            tiles.append(t)
    for b, outs in bricks.items():
        print(f"brick {b}: {'DEFECT' if 'bad' in outs else 'GOOD'} ({outs.count('bad')} of {len(outs)} views bad)")
    if a.sheet and tiles:
        cols = 4
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(a.sheet), sheet)
        print("sheet:", a.sheet)


if __name__ == "__main__":
    main()
