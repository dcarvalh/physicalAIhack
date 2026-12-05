"""Crop raw inspection frames into the PatchCore and YOLO datasets.

    python -m vision.prepare [--raw data/raw] [--sim path/to/isaac_renders] [--holdout 0.2]

data/raw/{good,marked,empty}/*.png      full frames from vision.collect
  -> data/patchcore/train/good          PatchCore memory bank (good only)
     data/patchcore/test/{good,marked}  held out: threshold + stats
  -> data/yolo_cls/train/{good,defect}  classifier training (+ sim renders, if given)
     data/yolo_cls/val/{good,defect}    REAL photos only, so val accuracy says whether sim helps

The held-out set is the most RECENT captures per label (Ricotta Pi's tip: burst frames are near duplicates, so a
random split overstates accuracy). --sim takes a folder with good/ and defect/ (or marked/) subfolders of crops
that are already square around the brick; they are only resized.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

from . import config as vconfig
from .crop import cut

IMG = (".png", ".jpg", ".jpeg")


def images(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*") if p.suffix.lower() in IMG) if d.exists() else []


def write(src: Path, dst: Path, box, size: int) -> None:
    img = cv2.imread(str(src))
    if img is None:
        print("skip unreadable", src)
        return
    out = cut(img, box, size) if box else cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst.with_suffix(".png")), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=vconfig.path("data/raw"))
    ap.add_argument("--out", type=Path, default=vconfig.path("data"))
    ap.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="default: data/raw/crop_box.json, then [crop] box")
    ap.add_argument("--sim", type=Path, help="sim renders with good/ and defect/ subfolders (YOLO train only)")
    ap.add_argument("--holdout", type=float, default=0.2)
    a = ap.parse_args()
    cfg = vconfig.load()
    size = int(cfg["crop"]["size"])

    box = a.box
    if not box and (a.raw / "crop_box.json").exists():
        box = json.loads((a.raw / "crop_box.json").read_text())["box"]
    if not box and cfg["crop"].get("box"):
        box = cfg["crop"]["box"]
    if not box:
        raise SystemExit("No crop box: run vision.collect with --calibration or --box, or pass --box here.")
    print("crop box", box, "size", size)

    for d in ("patchcore", "yolo_cls"):
        shutil.rmtree(a.out / d, ignore_errors=True)
    counts: dict[str, int] = {}
    for label in ("good", "marked", "empty"):
        files = images(a.raw / label)
        k = max(1, int(round(len(files) * a.holdout))) if files else 0
        train, test = files[:-k] if k else files, files[-k:] if k else []
        yolo = "good" if label == "good" else "defect" if label == "marked" else None
        for f in train:
            if label == "good":
                write(f, a.out / "patchcore/train/good" / f.name, box, size)
            if yolo:
                write(f, a.out / f"yolo_cls/train/{yolo}" / f.name, box, size)
        for f in test:
            if label in ("good", "marked"):
                write(f, a.out / f"patchcore/test/{label}" / f.name, box, size)
            if yolo:
                write(f, a.out / f"yolo_cls/val/{yolo}" / f.name, box, size)
        counts[label] = len(files)
        print(f"{label}: {len(train)} train, {len(test)} held out")
    if a.sim:
        for src, dst in (("good", "good"), ("defect", "defect"), ("marked", "defect")):
            for f in images(a.sim / src):
                write(f, a.out / f"yolo_cls/train/{dst}" / f"sim_{f.stem}.png", None, size)
                counts[f"sim_{dst}"] = counts.get(f"sim_{dst}", 0) + 1
    print("done:", counts)
    if counts.get("good", 0) < 100:
        print("WARNING: fewer than 100 good frames. Aim for ~200 covering every colour and grasp direction.")
    if counts.get("marked", 0) < 20:
        print("WARNING: fewer than 20 marked frames: the threshold will be a guess.")


if __name__ == "__main__":
    main()
