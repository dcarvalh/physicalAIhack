"""Heatmap of where the brick starts in every pick episode (overhead camera, first frame).

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/brick_heatmap.py                    # ~/vla-recordings/pick -> runs/brick_heatmap.png
  $PY src/vla/brick_heatmap.py --src ~/vla-recordings/pick --out runs/brick_heatmap.png

Brick = largest saturated non-green/blue blob right of the plates (x > 450, y < 640 at 1280x720).
Dots = brick at episode start; shading = density (darker orange = more episodes nearby).
Background = median of all start frames (bricks vanish), grey. Positions also saved as <out>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

GRID_XY = (500, 860, 200, 530)   # x0, x1, y0, y1 of the taped area in the 1280x720 overhead image (estimate)
GRID_N = 4
TARGET_PER_CELL = 6


def coverage_map(base: np.ndarray, found: list, out: Path):
    """4x4 grid over the taped area: per cell how many starts so far and how many more to reach the target."""
    x0, x1, y0, y1 = GRID_XY
    n = GRID_N
    cnt = np.zeros((n, n), int)
    for x, y in found:
        c = min(n - 1, max(0, int((x - x0) / (x1 - x0) * n)))
        r = min(n - 1, max(0, int((y - y0) / (y1 - y0) * n)))
        cnt[r, c] += 1
    img = base.copy()
    cw, ch = (x1 - x0) / n, (y1 - y0) / n
    lo, hi = np.array([235, 225, 205], np.float32), np.array([150, 70, 20], np.float32)   # BGR light -> dark blue
    for r in range(n):
        for c in range(n):
            need = max(0, TARGET_PER_CELL - cnt[r, c])
            t = need / TARGET_PER_CELL
            a, b = (int(x0 + c * cw), int(y0 + r * ch)), (int(x0 + (c + 1) * cw), int(y0 + (r + 1) * ch))
            over = img.copy()
            cv2.rectangle(over, a, b, tuple(int(v) for v in lo * (1 - t) + hi * t), -1)
            img = cv2.addWeighted(over, 0.75 if need else 0.35, img, 0.25 if need else 0.65, 0)
            cv2.rectangle(img, a, b, (255, 255, 255), 2)
            ink = (255, 255, 255) if t > 0.5 else (40, 40, 40)
            cv2.putText(img, f"+{need}" if need else "done", (a[0] + 10, a[1] + 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, 2, cv2.LINE_AA)
            cv2.putText(img, f"have {cnt[r, c]}", (a[0] + 10, a[1] + 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    for x, y in found:
        cv2.circle(img, (int(x), int(y)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 3, (40, 40, 40), -1, cv2.LINE_AA)
    W = img.shape[1]
    bar = np.full((90, W, 3), 255, np.uint8)
    cv2.putText(bar, f"Coverage plan: {int(np.maximum(0, TARGET_PER_CELL - cnt).sum())} more picks to reach "
                     f"{TARGET_PER_CELL} per cell", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(bar, "+N = picks still needed in that cell (darker = more needed); dots = starts so far",
                (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([bar, img]))
    return cnt


LO = np.array([170, 215, 253], np.float32)   # BGR, light orange (few)
HI = np.array([10, 70, 200], np.float32)     # BGR, dark orange (many)


def find_brick(bgr: np.ndarray):
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    m = ((s > 60) & (v > 90) & ~((h > 35) & (h < 130))).astype(np.uint8)
    m[:, :450] = 0
    m[640:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = max(range(1, n), key=lambda j: st[j, 4])
    return None if st[i, 4] < 300 else (float(cen[i][0]), float(cen[i][1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(Path.home() / "vla-recordings" / "pick"))
    ap.add_argument("--out", default="runs/brick_heatmap.png")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{Path(args.src).name}", root=Path(args.src).expanduser())
    key = next(k for k in ds.meta.features if "overhead" in k)
    frames, pts = [], []
    for e, i in enumerate(int(x) for x in ds.meta.episodes["dataset_from_index"]):
        rgb = (ds[i][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        frames.append(bgr)
        p = find_brick(bgr)
        pts.append(p)
        if p is None:
            print(f"episode {e}: no brick found", flush=True)
    found = [p for p in pts if p]
    g = cv2.cvtColor(cv2.cvtColor(np.median(np.stack(frames), axis=0).astype(np.uint8), cv2.COLOR_BGR2GRAY),
                     cv2.COLOR_GRAY2BGR)
    base = cv2.addWeighted(g, 0.55, np.full_like(g, 255), 0.45, 0).astype(np.float32)
    H, W = g.shape[:2]
    dens = np.zeros((H, W), np.float32)
    for x, y in found:
        dens[int(y), int(x)] += 1
    dens = cv2.GaussianBlur(dens, (0, 0), 40)
    dens /= max(dens.max(), 1e-6)
    col = LO * (1 - dens[..., None]) + HI * dens[..., None]
    a = np.clip(dens * 1.2, 0, 0.85)[..., None]
    img = (base * (1 - a) + col * a).astype(np.uint8)
    for x, y in found:
        cv2.circle(img, (int(x), int(y)), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 5, (40, 40, 40), -1, cv2.LINE_AA)
    bar = np.full((90, W, 3), 255, np.uint8)
    cv2.putText(bar, f"Brick start positions, {len(found)} of {len(pts)} pick episodes (overhead camera)",
                (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(bar, "dot = brick at episode start; shading = density (darker = more episodes nearby)",
                (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
    for i in range(200):
        t = i / 199
        cv2.line(bar, (W - 240 + i, 50), (W - 240 + i, 70), tuple(int(v) for v in LO * (1 - t) + HI * t), 1)
    cv2.putText(bar, "few", (W - 290, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(bar, "many", (W - 80, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([bar, img]))
    cov = out.with_name(out.stem.replace("heatmap", "coverage") + out.suffix)
    cnt = coverage_map(base.astype(np.uint8), found, cov)
    print(f"coverage map -> {cov}\n{cnt}", flush=True)
    out.with_suffix(".json").write_text(json.dumps(
        [{"episode": e, "x": None if p is None else round(p[0]), "y": None if p is None else round(p[1])}
         for e, p in enumerate(pts)], indent=1))
    print(f"{len(found)}/{len(pts)} bricks found -> {out}", flush=True)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- live use by record_pick.py
ROTATIONS = (0, 30, 60, 90)


def cell_of(p):
    """Grid cell (row, col) of a brick position (overhead 1280x720 px), or None outside the grid."""
    if p is None:
        return None
    x0, x1, y0, y1 = GRID_XY
    if not (x0 <= p[0] < x1 and y0 <= p[1] < y1):
        return None
    return int((p[1] - y0) / (y1 - y0) * GRID_N), int((p[0] - x0) / (x1 - x0) * GRID_N)


def dataset_positions(root: Path) -> list:
    """Brick start position of every episode of a finished dataset (first overhead frame)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"local/{root.name}", root=root)
    key = next(k for k in ds.meta.features if "overhead" in k)
    out = []
    for i in (int(x) for x in ds.meta.episodes["dataset_from_index"]):
        rgb = (ds[i][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        out.append(find_brick(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
    return out


def next_target(positions: list, last_cell=None, rng=np.random):
    """Least-covered cell (random among ties, not the same as last time) and a rotation to use."""
    cnt = np.zeros((GRID_N, GRID_N), int)
    for p in positions:
        c = cell_of(p)
        if c:
            cnt[c] += 1
    cells = [(r, c) for r in range(GRID_N) for c in range(GRID_N) if (r, c) != last_cell]
    low = min(cnt[rc] for rc in cells)
    pick = [rc for rc in cells if cnt[rc] == low]
    rc = pick[rng.randint(len(pick))]
    return rc, ROTATIONS[len(positions) % len(ROTATIONS)], cnt


def draw_target(tile: np.ndarray, scale: float, target, cnt, brick=None):
    """Draw the grid, the next target cell (green) and the live brick on an overhead tile (BGR)."""
    x0, x1, y0, y1 = (v * scale for v in GRID_XY)
    cw, ch = (x1 - x0) / GRID_N, (y1 - y0) / GRID_N
    for r in range(GRID_N):
        for c in range(GRID_N):
            a, b = (int(x0 + c * cw), int(y0 + r * ch)), (int(x0 + (c + 1) * cw), int(y0 + (r + 1) * ch))
            cv2.rectangle(tile, a, b, (200, 200, 200), 1)
            cv2.putText(tile, str(cnt[r, c]), (a[0] + 3, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (200, 200, 200), 1, cv2.LINE_AA)
    (r, c), rot = target
    a, b = (int(x0 + c * cw), int(y0 + r * ch)), (int(x0 + (c + 1) * cw), int(y0 + (r + 1) * ch))
    cv2.rectangle(tile, a, b, (0, 230, 0), 3)
    cv2.putText(tile, f"NEXT {rot}deg", (a[0], a[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 2, cv2.LINE_AA)
    if brick is not None:
        cv2.circle(tile, (int(brick[0] * scale), int(brick[1] * scale)), 6,
                   (0, 230, 0) if cell_of(brick) == (r, c) else (0, 0, 255), 2, cv2.LINE_AA)
