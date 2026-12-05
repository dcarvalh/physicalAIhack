"""Check the PatchCore photos in data/raw before training. Read only (unless --move-bad).

  PYTHONPATH=src python3 -m vision.qc_photos                 # data/raw -> data/raw/qc/report.md + contact sheets
  PYTHONPATH=src python3 -m vision.qc_photos --move-bad      # also move flagged photos to data/raw_rejected/

Works on what vision.collect_sweep writes (data/raw/{good,marked,empty}/MMDD-HHMMSS_vKK_roll+NNNN.png plus
collect_sweep.jsonl) and on from_recordings' 0rec_* photos. Crops with data/raw/crop_box.json like vision.prepare.

Flags per photo:
  no brick / brick cut by crop   good or marked photo without a whole brick in the crop (dropped, slipped)
  brick in empty photo           an "empty" photo that shows a brick
  blurry                         edge steepness / contrast around the brick < 0.7 x the median of its angle
  lighting                       wall (non-brick pixels) brightness or colour > --light-tol grey levels from the
                                 median of all photos: auto exposure, a shadow, the room light changed
  brick hidden                   brick area < 0.5 x the median of its angle: fingers in front, brick tilted
  pose off                       arm > 3 units from `inspect` when the photo was taken (from collect_sweep.jsonl)
  duplicate                      byte-identical to another photo
Info (not flagged): which of sort_cycle's --views angles each photo is nearest to. Photos > 6 units from every
run angle are counted as "other angle": fine for a shared model, unused by a per-angle model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig
from .from_recordings import BOX, INSPECT, JOINTS, POSES, ROLL, brick_stats, sheet

IMG = (".png", ".jpg", ".jpeg")
LABELS = ("good", "marked", "empty")


def crop(img: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    return img[y:y + h, x:x + w]


def wall(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Median BGR of the non-brick pixels."""
    from .inspector import brick_mask
    m = brick_mask(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), grow_px=12)
    px = crop_bgr[~m] if m is not None else crop_bgr.reshape(-1, 3)
    return np.median(px.reshape(-1, 3), axis=0) if len(px) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=vconfig.path("data/raw"))
    ap.add_argument("--views", type=int, default=4, help="sort_cycle --views")
    ap.add_argument("--light-tol", type=float, default=12.0, help="grey levels")
    ap.add_argument("--move-bad", action="store_true", help="move flagged photos to <raw>_rejected/<label>/")
    a = ap.parse_args()

    box_file = a.raw / "crop_box.json"
    box = json.loads(box_file.read_text())["box"] if box_file.exists() else BOX
    lo, hi = POSES["inspect_roll_sweep"]
    angles = np.linspace(lo, hi, a.views) if a.views > 1 else np.array([INSPECT[ROLL]])
    joints = {}
    for log in a.raw.glob("*.jsonl"):
        for line in log.read_text().splitlines():
            try:
                r = json.loads(line)
                joints[r["file"]] = np.array([r["joints"][j] for j in JOINTS], float)
            except (ValueError, KeyError, TypeError):
                pass

    rows, seen = [], {}
    for label in LABELS:
        for f in sorted(p for p in (a.raw / label).glob("*") if p.suffix.lower() in IMG):
            img = cv2.imread(str(f))
            rel = f"{label}/{f.name}"
            r = {"file": rel, "label": label, "flags": []}
            rows.append(r)
            if img is None:
                r["flags"].append("unreadable")
                continue
            digest = hashlib.md5(img.tobytes()).hexdigest()
            if digest in seen:
                r["flags"].append(f"duplicate of {seen[digest]}")
            seen.setdefault(digest, rel)
            m = re.search(r"roll([+-]\d+)", f.stem)
            roll = float(m.group(1)) if m else None
            if roll is not None:
                k = int(np.argmin(np.abs(angles - roll)))
                r["roll"], r["view"] = roll, f"v{k} ({angles[k]:+.0f})" if abs(angles[k] - roll) <= 6 else "other angle"
            else:
                r["roll"], r["view"] = None, "unknown angle"
            r["brick_id"] = f.stem.split("_v")[0] if "_v" in f.stem else f.stem
            c = crop(img, box)
            st = brick_stats(c)
            r["stats"] = st
            w = wall(c)
            r["wall"] = None if w is None else [round(float(v), 1) for v in w]
            if label == "empty":
                if st is not None and st["area"] > 0.05:
                    r["flags"].append("brick in empty photo")
            elif st is None:
                r["flags"].append("no brick")
            elif st["touches_edge"]:
                r["flags"].append("brick cut by crop")
            if rel in joints:
                err = np.abs(joints[rel] - INSPECT)
                err[ROLL] = err[5] = 0
                if err.max() > 3.0:
                    r["flags"].append(f"pose off ({JOINTS[int(err.argmax())]} {err.max():.1f})")

    # relative checks: per angle (sharpness, brick size), over all photos (wall colour)
    walls = np.array([r["wall"] for r in rows if r.get("wall")])
    ref = np.median(walls, axis=0) if len(walls) else None
    with_brick = [r for r in rows if r.get("stats") and r["label"] != "empty"]
    for v in sorted({r["view"] for r in with_brick}):
        grp = [r for r in with_brick if r["view"] == v]
        s_med = float(np.median([r["stats"]["sharp"] for r in grp]))
        a_med = float(np.median([r["stats"]["area"] for r in grp]))
        for r in grp:
            if r["stats"]["sharp"] < 0.7 * s_med:
                r["flags"].append(f"blurry ({r['stats']['sharp']:.2f} vs {s_med:.2f})")
            if r["stats"]["area"] < 0.5 * a_med:
                r["flags"].append(f"brick hidden ({r['stats']['area']:.2f} vs {a_med:.2f})")
    for r in rows:
        if ref is not None and r.get("wall"):
            d = np.abs(np.array(r["wall"]) - ref)
            if d.max() > a.light_tol:
                r["flags"].append(f"lighting (wall {r['wall']} vs {ref.round(0).tolist()})")

    # report
    out = a.raw / "qc"
    out.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if not r["flags"]]
    table: dict[str, dict[str, int]] = {}
    for r in ok:
        if r["label"] == "good":
            col = r["stats"]["colour"] if r.get("stats") else "?"
            table.setdefault(col, {}).setdefault(r["view"], 0)
            table[col][r["view"]] += 1
    views = sorted({v for t in table.values() for v in t})
    flag_counts: dict[str, int] = {}
    for r in rows:
        for fl in r["flags"]:
            k = fl.split(" (")[0].split(" of ")[0]
            flag_counts[k] = flag_counts.get(k, 0) + 1
    lines = [f"# Photo QC: {a.raw}", "",
             f"{len(rows)} photos, {len(ok)} pass, {len(rows) - len(ok)} flagged. Wall reference (BGR): "
             f"{None if ref is None else ref.round(0).tolist()}", "",
             "Flags: " + (", ".join(f"{k} {n}" for k, n in sorted(flag_counts.items())) or "none"), "",
             "## Good photos that pass, per brick colour and inspection angle", "",
             "| colour | " + " | ".join(views) + " | total |", "|---" * (len(views) + 2) + "|"]
    for col, t in sorted(table.items()):
        lines.append(f"| {col} | " + " | ".join(str(t.get(v, 0)) for v in views) + f" | {sum(t.values())} |")
    per_label = {lb: sum(1 for r in ok if r["label"] == lb) for lb in LABELS}
    lines += ["", f"Passing per label: {per_label}. Aim: >= 30 good per angle (every colour), >= 20 marked "
              "with the mark in view, a few empty.", "", "## Flagged", ""]
    lines += [f"- {r['file']}: {'; '.join(r['flags'])}" for r in rows if r["flags"]] or ["none"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "report.json").write_text(json.dumps(rows, indent=1, default=str))
    for v in sorted({r["view"] for r in rows if "view" in r}):
        tiles = []
        for r in rows:
            if r.get("view") == v:
                img = cv2.imread(str(a.raw / r["file"]))
                if img is not None:
                    tiles.append((crop(img, box), f"{r['label'][0]} {r['brick_id'][-6:]}", not r["flags"]))
        sheet(tiles, out / f"sheet_{re.sub(r'[^A-Za-z0-9+-]', '', v)}.jpg")
    print("\n".join(lines[:12 + len(table)]))
    print(f"\nfull report: {out / 'report.md'}; contact sheets (flagged = red border): {out}/sheet_*.jpg")

    if a.move_bad:
        rej = a.raw.parent / f"{a.raw.name}_rejected"
        n = 0
        for r in rows:
            if r["flags"]:
                dst = rej / r["file"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(a.raw / r["file"]), str(dst))
                n += 1
        print(f"moved {n} flagged photos to {rej} (move them back to undo)")


if __name__ == "__main__":
    main()
