"""Random, balanced brick layouts for multi-brick pick recording (no human bias in where bricks go).

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY -I src/vla/brick_layout.py              # window: copy the layout onto the table, n = next layout, q = quit
  $PY -I src/vla/brick_layout.py --max 5 --seed 1

Each layout: N bricks (1..--max) in N different cells of the 4x4 grid over the taped area (same GRID_XY as
brick_heatmap.py / record_pick.py), random spot inside the cell, random rotation, random colour. Cells are drawn
least-used first (counts kept in runs/brick_layout/counts.json across sessions), so coverage stays even.
With --touch probability one brick is moved to touch another (cluttered case).

Pick rule (Peter, 6 Dec): always pick the brick CLOSEST TO THE ROBOT BASE. Bricks are numbered in that order:
record one episode per brick (1, then 2, ...) without resetting; press n for a new layout when the table is empty.
Drawn on the overhead reference image (the recorder holds the live cameras). Layouts logged to layouts.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
GRID_XY = (500, 860, 200, 530)   # x0, x1, y0, y1 of the taped area, 1280x720 overhead (as brick_heatmap.py)
GRID_N = 4
BASE_XY = (660, -150)            # robot base in overhead pixels (above the frame; estimate, --base to change)
BRICK_PX = 70                    # 2x2 Duplo side in overhead pixels (approx.)
COLOURS = {"red": (40, 40, 220), "yellow": (40, 210, 240), "orange": (30, 130, 250), "pink": (190, 120, 255)}
OUT = REPO / "runs" / "brick_layout"


def load_counts() -> np.ndarray:
    f = OUT / "counts.json"
    return np.array(json.loads(f.read_text())) if f.exists() else np.zeros(GRID_N * GRID_N, int)


def make_layout(rng, counts, n, touch_p, colours):
    x0, x1, y0, y1 = GRID_XY
    cw, ch = (x1 - x0) / GRID_N, (y1 - y0) / GRID_N
    # least-used cells first, random tie-break
    order = sorted(range(GRID_N * GRID_N), key=lambda c: (counts[c], rng.random()))
    cells = order[:n]
    m = BRICK_PX / 2
    bricks = []
    for c in cells:
        r, k = divmod(c, GRID_N)
        cx = x0 + k * cw + rng.uniform(min(m, cw / 2), max(cw - m, cw / 2))
        cy = y0 + r * ch + rng.uniform(min(m, ch / 2), max(ch - m, ch / 2))
        bricks.append({"cell": c, "x": cx, "y": cy, "angle": rng.uniform(0, 90), "colour": rng.choice(colours)})
    if n > 1 and rng.random() < touch_p:   # move one brick next to another so they touch
        a, b = rng.choice(n, 2, replace=False)
        ang = rng.uniform(0, 2 * np.pi)
        bricks[b]["x"] = float(np.clip(bricks[a]["x"] + BRICK_PX * np.cos(ang), x0 + m, x1 - m))
        bricks[b]["y"] = float(np.clip(bricks[a]["y"] + BRICK_PX * np.sin(ang), y0 + m, y1 - m))
        bricks[b]["angle"] = bricks[a]["angle"]
    for br in bricks:   # cell = where it ended up
        br["cell"] = int(min((br["y"] - y0) // ch, GRID_N - 1) * GRID_N + min((br["x"] - x0) // cw, GRID_N - 1))
    bricks.sort(key=lambda br: np.hypot(br["x"] - BASE_XY[0], br["y"] - BASE_XY[1]))   # pick order
    return bricks


def draw(bg, bricks, counts, idx):
    im = bg.copy()
    x0, x1, y0, y1 = GRID_XY
    for i in range(GRID_N + 1):
        x = int(x0 + i * (x1 - x0) / GRID_N)
        y = int(y0 + i * (y1 - y0) / GRID_N)
        cv2.line(im, (x, y0), (x, y1), (120, 120, 120), 1)
        cv2.line(im, (x0, y), (x1, y), (120, 120, 120), 1)
    for c, v in enumerate(counts):
        r, k = divmod(c, GRID_N)
        cv2.putText(im, str(v), (int(x0 + k * (x1 - x0) / GRID_N) + 4, int(y0 + r * (y1 - y0) / GRID_N) + 16),
                    0, 0.45, (90, 90, 90), 1)
    for i, br in enumerate(bricks, 1):
        box = cv2.boxPoints(((br["x"], br["y"]), (BRICK_PX, BRICK_PX), br["angle"])).astype(np.int32)
        cv2.fillPoly(im, [box], COLOURS.get(br["colour"], (200, 200, 200)))
        cv2.polylines(im, [box], True, (0, 0, 0), 2)
        cv2.putText(im, str(i), (int(br["x"]) - 9, int(br["y"]) + 10), 0, 1.0, (0, 0, 0), 3)
    bx = int(np.clip(BASE_XY[0], 0, im.shape[1] - 1))
    cv2.arrowedLine(im, (bx, 60), (bx, 5), (255, 0, 255), 3)
    cv2.putText(im, "robot base", (bx + 10, 40), 0, 0.7, (255, 0, 255), 2)
    cv2.putText(im, f"layout {idx}: {len(bricks)} bricks - pick in order 1..{len(bricks)} (closest to base first)",
                (20, 700), 0, 0.8, (0, 0, 0), 2)
    cv2.putText(im, "n = next layout (table empty)   q = quit", (20, 670), 0, 0.7, (0, 0, 0), 2)
    return im


def main():
    global BASE_XY
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=5, help="most bricks per layout (N drawn from 1..max)")
    ap.add_argument("--min", type=int, default=1)
    ap.add_argument("--touch", type=float, default=0.15, help="chance one brick touches another")
    ap.add_argument("--colours", default="red,yellow,orange,pink", help="colours of the bricks you have")
    ap.add_argument("--base", help="robot base x,y in overhead pixels (default 660,-150)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--bg", default=str(next((p for p in (REPO, Path.home() / "physicalAIhack") if (p / "runs/camera_check/reference/overhead.png").exists()), REPO) / "runs/camera_check/reference/overhead.png"))
    args = ap.parse_args()
    if args.base:
        BASE_XY = tuple(float(v) for v in args.base.split(","))
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(Path(cv2.__file__).parent / "qt" / "plugins"))
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    bg = cv2.imread(args.bg)
    if bg is None:
        bg = np.full((720, 1280, 3), 235, np.uint8)
    bg = cv2.addWeighted(bg, 0.55, np.full_like(bg, 255), 0.45, 0)   # faded, so the bricks stand out
    counts = load_counts()
    colours = args.colours.split(",")
    idx = 0
    while True:
        idx += 1
        n = int(rng.integers(args.min, args.max + 1))
        bricks = make_layout(rng, counts, n, args.touch, colours)
        for br in bricks:
            counts[br["cell"]] += 1
        (OUT / "counts.json").write_text(json.dumps(counts.tolist()))
        with open(OUT / "layouts.jsonl", "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y%m%d-%H%M%S"), "bricks": bricks}) + "\n")
        print(f"layout {idx}: {n} bricks, cells {[br['cell'] for br in bricks]} (pick order)")
        cv2.imshow("brick layout", cv2.resize(draw(bg, bricks, counts, idx), (960, 540)))
        while True:
            k = cv2.waitKey(100) & 0xFF
            if k in (ord("q"), 27):
                return
            if k == ord("n"):
                break


# ---- used by record_pick.py --pick-only --layout (live overlay on the recorder's overhead view) ----

def next_layout(rng, n_min=1, n_max=5, touch_p=0.15, colours=("red", "yellow", "orange", "pink")):
    """New balanced layout; updates the shared cell counts and logs it (same files as the window above)."""
    OUT.mkdir(parents=True, exist_ok=True)
    counts = load_counts()
    bricks = make_layout(rng, counts, int(rng.integers(n_min, n_max + 1)), touch_p, list(colours))
    for br in bricks:
        counts[br["cell"]] += 1
    (OUT / "counts.json").write_text(json.dumps(counts.tolist()))
    with open(OUT / "layouts.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y%m%d-%H%M%S"), "bricks": bricks}) + "\n")
    return bricks


def draw_live(tile, scale, bricks, li):
    """Outlines of the layout on a live overhead tile (BGR, scaled from 1280x720): picked = grey,
    next = thick green, later = colour outline. Numbers = pick order (closest to the base first)."""
    for i, br in enumerate(bricks):
        box = (cv2.boxPoints(((br["x"], br["y"]), (BRICK_PX, BRICK_PX), br["angle"])) * scale).astype(np.int32)
        col = (150, 150, 150) if i < li else (0, 230, 0) if i == li else COLOURS.get(br["colour"], (255, 255, 255))
        cv2.polylines(tile, [box], True, col, 3 if i == li else 2, cv2.LINE_AA)
        txt = f"{i + 1}{' ' + br['colour'] if i >= li else ''}"
        cv2.putText(tile, txt, (int(br["x"] * scale) - 8, int(br["y"] * scale) - int(BRICK_PX * scale / 2) - 4),
                    0, 0.45, col, 2, cv2.LINE_AA)
    cv2.putText(tile, f"NEXT: #{min(li + 1, len(bricks))} of {len(bricks)}", (8, 18), 0, 0.55, (0, 230, 0), 2,
                cv2.LINE_AA)


def log_episode(path, episode, bricks, li):
    """Which layout and brick each kept pick episode used (bricks on the table = bricks[li:])."""
    with open(path, "a") as f:
        f.write(json.dumps({"episode": episode, "picked": li, "bricks": bricks}) + "\n")


if __name__ == "__main__":
    main()
