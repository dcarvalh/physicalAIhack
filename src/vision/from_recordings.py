"""Reuse the recorded pick/place demos as PatchCore photos: brick held at the inspect pose, side D415, still, sharp.

Run on the robot laptop, from the repo root (Studio's venv has lerobot; nothing moves, no camera is opened):

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  PYTHONPATH=src $PY -m vision.from_recordings                      # pick_inspect + place -> data/raw_rec/
  PYTHONPATH=src $PY -m vision.from_recordings --report-only        # counts + contact sheet, writes no photos
  cp data/raw_rec/good/* data/raw/good/   # add them to the collect_sweep photos, then vision.prepare as usual

Sources (all at the `inspect` pose of src/vla/poses.json, the pose sort_cycle.py inspects at):
  1. ~/vla-recordings/pick_inspect/ep_*/view_*.jpg: the side-D415 photo record_pick.py took after every kept pick
     (1280x720, same crop box). Label from its meta.json (b at record time = defect -> marked/).
  2. ~/vla-recordings/place (LeRobot): every place demo starts with the brick held at the inspect pose. Frames from
     the "table side camera" where the arm is within --pose-tol of `inspect`, the gripper holds a brick and nothing
     moves, sharp enough and with a brick in the crop. A green-plate demo is always a good brick (record_pick sends
     defects to blue); blue demos are alternating good ones or defects, so they are used only with --blue-as-good.

Every photo is a full 1280x720 frame (vision.prepare crops it with data/raw_rec/crop_box.json, written here from
poses.json). Names carry source, episode and wrist roll, e.g. place_e012_f0004_roll-053.png, so you can split them
per inspection angle. They start with "0rec_" so vision.prepare's holdout (newest names) stays real collect_sweep
photos: the recorded ones are near duplicates of each other (pick_inspect and place show the same grasp seconds
apart), so holding them out would overstate accuracy. Also writes data/raw_rec/report.json and contact_sheet.jpg (crops, rejected ones in red).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import config as vconfig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ROLL, GRIP = 4, 5
POSES = json.loads(vconfig.path("src/vla/poses.json").read_text())
INSPECT = np.array([POSES["inspect"][j] for j in JOINTS], float)
BOX = [int(v) for v in POSES["inspection_crop_xywh_1280x720"]]   # x, y, w, h at 1280x720
FULL = (1280, 720)
HOLD = (14.0, 26.0)      # gripper closed on a Duplo (PickJudge in record_pick.py); empty closes to 8-13
REC = Path.home() / "vla-recordings"
SIDE = "table side camera"


def crop_of(bgr: np.ndarray) -> np.ndarray:
    """The inspection crop (scaled if the frame is not 1280x720)."""
    H, W = bgr.shape[:2]
    sx, sy = W / FULL[0], H / FULL[1]
    x, y, w, h = BOX
    return bgr[int(y * sy):int((y + h) * sy), int(x * sx):int((x + w) * sx)]


def brick_stats(crop_bgr: np.ndarray) -> dict | None:
    """Brick blob in the crop (vision.inspector.brick_mask), its colour, and sharpness on the brick only."""
    from .inspector import brick_mask
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    m = brick_mask(rgb, grow_px=0)
    if m is None:
        return None
    ys, xs = np.nonzero(m)
    edge = min(xs.min(), ys.min(), m.shape[1] - 1 - xs.max(), m.shape[0] - 1 - ys.max())
    # sharpness = steepest edges around the brick / its contrast: blur flattens the edges, and dividing by the
    # contrast keeps it independent of the brick's colour (a raw Laplacian variance scores red on grey low, and
    # sensor noise inflates it)
    gray = cv2.GaussianBlur(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    region = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)   # brick + its outline
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))[region]
    lo_, hi_ = np.percentile(gray[region], [5, 95])
    fine, coarse = float(np.percentile(grad, 99)), float(hi_ - lo_)
    hue = float(np.median(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)[..., 0][m]))
    return {"area": round(float(m.mean()), 3), "sharp": round(float(fine / max(coarse, 1e-6)), 3),
            "colour": colour_name(hue), "touches_edge": bool(edge <= 2)}


def colour_name(h: float) -> str:   # OpenCV hue 0-179
    for lim, name in ((8, "red"), (20, "orange"), (35, "yellow"), (85, "green"), (130, "blue"), (160, "purple")):
        if h < lim:
            return name
    return "red/pink"


def accept(st: dict | None, min_sharp: float) -> str:
    """'' if usable, else why not."""
    if st is None:
        return "no brick in crop"
    if st["touches_edge"]:
        return "brick cut by crop"
    if st["sharp"] < min_sharp:
        return f"blurry ({st['sharp']:.2f})"
    return ""


# -- source 1: pick_inspect photos ---------------------------------------------------------------------------------
def from_pick_inspect(root: Path, min_sharp: float):
    for ep in sorted(root.glob("ep_*")):
        meta = json.loads((ep / "meta.json").read_text()) if (ep / "meta.json").exists() else {}
        rolls = {v["file"]: v.get("roll") for v in meta.get("views", [])}
        for f in sorted(ep.glob("view_*.jpg")):
            img = cv2.imread(str(f))
            if img is None:
                continue
            st = brick_stats(crop_of(img))
            roll = rolls.get(f.name)
            roll = INSPECT[ROLL] if roll is None else roll
            label = "marked" if meta.get("label") == "defect" else "good"
            yield {"src": "pick_inspect", "episode": int(ep.name[3:]), "frame": int(f.stem[5:7]), "roll": roll,
                   "label": label, "why": accept(st, min_sharp), "stats": st}, img


# -- source 2: place demos (LeRobot) ---------------------------------------------------------------------------------
def still_mask(state: np.ndarray, win: int, tol: float) -> np.ndarray:
    """True where every joint moved < tol units per frame over +-win frames."""
    d = np.r_[np.inf, np.abs(np.diff(state[:, :5], axis=0)).max(1)]
    ok = d < tol
    return np.array([ok[max(0, i - win + 1):i + win + 1].all() for i in range(len(ok))])


def from_place(root: Path, a):
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{root.name}", root=root)
    key = next((k for k in ds.meta.camera_keys if SIDE in k or k.endswith(".side")), None)
    if key is None:
        raise SystemExit(f"{root}: no side camera in {ds.meta.camera_keys} (place_2cam dropped it: use place)")
    df = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))).sort_values("index")
    tasks = task_names(ds)
    for ep, g in df.groupby("episode_index"):
        task = tasks.get(int(g["task_index"].iloc[0]), "") if "task_index" in g else ""
        plate = "blue" if "blue" in task else "green" if "green" in task else "?"
        if plate != "green" and not a.blue_as_good:
            yield {"src": "place", "episode": int(ep), "frame": -1, "roll": None, "label": "good",
                   "why": f"{plate} plate demo (may be a defect; --blue-as-good to use)", "stats": None}, None
            continue
        st = np.stack(g["observation.state"].values).astype(float)
        near = np.abs(st[:, :4] - INSPECT[:4]).max(1) <= a.pose_tol
        held = (st[:, GRIP] >= HOLD[0]) & (st[:, GRIP] <= HOLD[1])
        cand = np.nonzero(near & held & still_mask(st, a.still_frames, a.still_tol))[0]
        if not len(cand):
            yield {"src": "place", "episode": int(ep), "frame": -1, "roll": None, "label": "good",
                   "why": "never still at the inspect pose holding a brick", "stats": None}, None
            continue
        # evenly spaced picks over the still frames at the pose (near duplicates anyway)
        picks = cand[np.linspace(0, len(cand) - 1, min(a.per_episode, len(cand))).round().astype(int)]
        for i in sorted(set(picks.tolist())):
            item = ds[int(g["index"].iloc[i])]
            rgb = (item[key].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            s = brick_stats(crop_of(img))
            yield {"src": "place", "episode": int(ep), "frame": int(i), "roll": round(float(st[i, ROLL]), 1),
                   "label": "good", "why": accept(s, a.min_sharp), "stats": s, "plate": plate,
                   "pose_err": round(float(np.abs(st[i, :4] - INSPECT[:4]).max()), 1)}, img


def task_names(ds) -> dict[int, str]:
    t = ds.meta.tasks
    try:   # v3: DataFrame indexed by task with a task_index column
        return {int(r["task_index"]): str(name) for name, r in t.iterrows()}
    except AttributeError:   # v2: {task_index: task}
        return {int(k): str(v) for k, v in dict(t).items()}


# -- output -----------------------------------------------------------------------------------------------------------
def sheet(tiles: list[tuple[np.ndarray, str, bool]], path: Path, tile: int = 128, cols: int = 12) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * tile, cols * tile, 3), 40, np.uint8)
    for n, (crop, text, ok) in enumerate(tiles):
        t = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
        if not ok:
            cv2.rectangle(t, (0, 0), (tile - 1, tile - 1), (0, 0, 255), 4)
        cv2.putText(t, text, (3, tile - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2)
        cv2.putText(t, text, (3, tile - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        r, c = divmod(n, cols)
        out[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 85])


def nearest_view(roll: float | None, views: int) -> str:
    """Which of sort_cycle's --views angles this roll is closest to, and how far (normalized units)."""
    if roll is None:
        return "-"
    lo, hi = POSES["inspect_roll_sweep"]
    angles = np.linspace(lo, hi, views) if views > 1 else np.array([INSPECT[ROLL]])
    k = int(np.argmin(np.abs(angles - roll)))
    return f"v{k} ({angles[k]:+.0f}, off {abs(angles[k] - roll):.0f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick-inspect", type=Path, default=REC / "pick_inspect", help="'' = skip")
    ap.add_argument("--place", type=Path, default=REC / "place", help="LeRobot place dataset with the side camera; '' = skip")
    ap.add_argument("--out", type=Path, default=vconfig.path("data/raw_rec"))
    ap.add_argument("--per-episode", type=int, default=3, help="place: frames kept per demo (near duplicates)")
    ap.add_argument("--pose-tol", type=float, default=4.0, help="place: max joint error to `inspect` (units)")
    ap.add_argument("--still-frames", type=int, default=4, help="place: still for +-this many frames")
    ap.add_argument("--still-tol", type=float, default=0.4, help="place: max joint change per frame (units)")
    ap.add_argument("--min-sharp", type=float, default=0.0,
                    help="edge steepness / contrast around the brick (blur lowers it); 0 = auto: 0.7 x the median per source")
    ap.add_argument("--blue-as-good", action="store_true", help="place: also use blue-plate demos (only if no defects were recorded)")
    ap.add_argument("--views", type=int, default=4, help="sort_cycle --views, to report which angle each photo matches")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    rows: list[tuple[dict, np.ndarray | None]] = []
    if str(a.pick_inspect) not in ("", ".") and a.pick_inspect.exists():
        rows += list(from_pick_inspect(a.pick_inspect, 0.0))
    else:
        print("no pick_inspect at", a.pick_inspect)
    if str(a.place) not in ("", ".") and a.place.exists():
        rows += list(from_place(a.place, a))
    else:
        print("no place dataset at", a.place)

    # sharpness: auto threshold relative to this camera's own photos (blur shows as a sharp drop)
    # per source: the place frames are decoded video, softer than the pick_inspect JPEGs even when still
    min_sharp = {}
    for src in sorted({r["src"] for r, _ in rows}):
        sharps = [r["stats"]["sharp"] for r, _ in rows if r["src"] == src and r["stats"] and not r["why"]]
        min_sharp[src] = round(a.min_sharp or (0.7 * float(np.median(sharps)) if sharps else 0.0), 3)
    for r, _ in rows:
        if not r["why"] and r["stats"]["sharp"] < min_sharp[r["src"]]:
            r["why"] = f"blurry ({r['stats']['sharp']:.2f} < {min_sharp[r['src']]:.2f})"

    if not a.report_only:
        for lab in ("good", "marked"):
            shutil.rmtree(a.out / lab, ignore_errors=True)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "crop_box.json").write_text(json.dumps({"box": BOX}))
    tiles, kept = [], []
    for r, img in rows:
        if img is None:
            continue
        roll = r["roll"]
        # "0rec_" sorts before collect_sweep's "MMDD-..." names, so if you copy these into data/raw/good,
        # vision.prepare still holds out the newest collect_sweep photos (these are near duplicates of each other)
        name = f"0rec_{r['src']}_e{r['episode']:03d}_f{r['frame']:04d}_roll{roll:+05.0f}.png"
        r["file"] = f"{r['label']}/{name}" if not r["why"] else None
        tiles.append((crop_of(img), f"{r['src'][:5]} {r['episode']} {r['label'][0]}", not r["why"]))
        if r["why"]:
            continue
        kept.append(r)
        if not a.report_only:
            (a.out / r["label"]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.out / r["label"] / name), img)
        r["view"] = nearest_view(roll, a.views)
    a.out.mkdir(parents=True, exist_ok=True)
    sheet(tiles, a.out / "contact_sheet.jpg")

    # report
    def count(key):
        c: dict[str, int] = {}
        for r in kept:
            c[str(key(r))] = c.get(str(key(r)), 0) + 1
        return dict(sorted(c.items()))
    rejected: dict[str, int] = {}
    for r, _ in rows:
        if r["why"]:
            k = r["why"].split(" (")[0]
            rejected[k] = rejected.get(k, 0) + 1
    rep = {"kept": len(kept), "by_source": count(lambda r: r["src"]), "by_label": count(lambda r: r["label"]),
           "by_colour": count(lambda r: r["stats"]["colour"]), "by_view": count(lambda r: r["view"]),
           "episodes_used": len({(r["src"], r["episode"]) for r in kept}), "rejected": rejected,
           "min_sharp": min_sharp, "crop_box": BOX, "rows": [r for r, _ in rows]}
    (a.out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    for k in ("kept", "by_source", "by_label", "by_colour", "by_view", "episodes_used", "rejected", "min_sharp"):
        print(f"{k:14s} {rep[k]}")
    print(f"report: {a.out / 'report.json'}   contact sheet: {a.out / 'contact_sheet.jpg'}")
    if not a.report_only:
        print(f"next: look at the contact sheet, then cp {a.out}/good/* data/raw/good/ and run vision.prepare")


if __name__ == "__main__":
    main()
