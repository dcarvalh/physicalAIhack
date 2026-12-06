"""Offline comparison on every saved brick (worst view per brick):
  MVP            old crop, max on brick mask, thr 0.635
  v5             tight+grey, top1%-median on brick mask, thr 0.24
  v5 clean       same, but dark areas inside the outline that touch its edge are dropped from the scored area
  MVP+v5         average of (MVP/0.635, v5/0.24), defect if >= 1
  MVP+v5 clean   average of (MVP/0.635, v5clean/0.24)
Per-brick numbers are given as a fraction of each setup's threshold (>= 1.00 = defect)."""
import glob, sys, os
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight, BOX
sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
os.environ["VISION_CONFIG"] = "/home/intel/physicalAIhack/data/detector_v2/vision_v2.toml"
from vision import config as vconfig
from vision.inspector import Inspector, brick_mask, brick_score
from vision.crop import cut

V2 = Path("/home/intel/physicalAIhack/data/detector_v2")
cfg = vconfig.load(); cfg["models"]["patchcore"] = "/home/intel/physicalAIhack/models/patchcore_v5_tight_grey"
v5 = Inspector(cfg)
cfg = vconfig.load(); cfg["models"]["patchcore"] = "/home/intel/physicalAIhack/models/patchcore"
mvp = Inspector(cfg)


def clean_mask(rgb, m):
    """Drop dark regions (board, shadow) that enter the outline from its edge; keep dark spots surrounded by brick."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    dark = ((hsv[..., 2] < 80) & m).astype(np.uint8)
    edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    n, lab = cv2.connectedComponents(dark)
    out = m.copy()
    for k in range(1, n):
        comp = lab == k
        if (comp & edge).any():
            out &= ~cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return out


def rule(a, m):
    v = a[m]
    return np.sort(v)[-max(1, v.size // 100):].mean() - np.median(v)


def view_scores(f):
    bgr = cv2.imread(str(f))
    rgb = tight(bgr, 330, True)[0]
    m = brick_mask(rgb)
    a = cv2.resize(np.asarray(v5._patchcore(rgb)[1], np.float32).squeeze(), m.shape[::-1])
    r = cv2.cvtColor(cut(bgr, BOX, 256), cv2.COLOR_BGR2RGB)
    return (brick_score(mvp._patchcore(r)[1], brick_mask(r)) / 0.635, rule(a, m) / 0.24, rule(a, clean_mask(rgb, m)) / 0.24)


def rounds(files):
    g = {}
    for f in files:
        g.setdefault(Path(f).name.split("_")[0], []).append(f)
    return g


good = rounds([V2 / "raw/good" / p.name for p in (V2 / "patchcore_v3/test/good").glob("*.png")])
good |= rounds(glob.glob(str(V2 / "test_raw/good/*.png")))
bad = rounds(glob.glob(str(V2 / "test_raw/marked/*.png")))
bad["dot brick"] = sorted(glob.glob(str(V2 / "raw/marked/*.png")))
INVISIBLE, SHAPE = "1205-235743", "1205-234916"

SETUPS = ["MVP", "v5", "v5 clean", "MVP+v5", "MVP+v5 clean"]


def brick(fs):
    vs = [view_scores(f) for f in fs]
    mv, n5, c5 = (max(x[i] for x in vs) for i in range(3))
    return {"MVP": mv, "v5": n5, "v5 clean": c5,
            "MVP+v5": max((x[0] + x[1]) / 2 for x in vs), "MVP+v5 clean": max((x[0] + x[2]) / 2 for x in vs)}


G = {k: brick(fs) for k, fs in good.items()}
B = {k: brick(fs) for k, fs in bad.items()}
real = [k for k in B if k not in (INVISIBLE, SHAPE)]
col = lambda xs: "".join(f"{x:>14s}" for x in xs)
print(f"{len(G)} good bricks, {len(real)} defects with a visible-or-partly-visible mark (+ invisible + new shape shown apart)\n")
print(f"{'':34s}" + col(SETUPS))
print(f"{'good wrongly rejected':34s}" + col([f"{sum(G[k][s] >= 1 for k in G)}/{len(G)}" for s in SETUPS]))
print(f"{'defects caught':34s}" + col([f"{sum(B[k][s] >= 1 for k in real)}/{len(real)}" for s in SETUPS]))
print(f"{'worst good (x thr)':34s}" + col([f"{max(G[k][s] for k in G):.2f}" for s in SETUPS]))
print(f"{'typical good, median (x thr)':34s}" + col([f"{np.median([G[k][s] for k in G]):.2f}" for s in SETUPS]))
print(f"{'weakest defect (x thr)':34s}" + col([f"{min(B[k][s] for k in real):.2f}" for s in SETUPS]))
print(f"{'gap = weakest defect / worst good':34s}" + col([f"{min(B[k][s] for k in real) / max(G[k][s] for k in G):.2f}" for s in SETUPS]))
print("\nper defect (x thr):")
for k in real + [INVISIBLE, SHAPE]:
    tag = " (invisible)" if k == INVISIBLE else " (new shape)" if k == SHAPE else ""
    print(f"  {k + tag:32s}" + col([f"{B[k][s]:.2f}" for s in SETUPS]))
print("\ngood bricks above 0.80 x thr in any setup:")
for k in G:
    if max(G[k].values()) >= 0.8:
        print(f"  {k:32s}" + col([f"{G[k][s]:.2f}" for s in SETUPS]))
