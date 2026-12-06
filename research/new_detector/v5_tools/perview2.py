"""Solution 2, redone carefully.
 - Only views within 7 deg of the 4 inspection angles are used (old 12-angle rounds: -97, -27, +26, +97 only),
   for good AND defect bricks, so every brick is judged on the same 4 views.
 - Per-view threshold = 0.24 x (stat of good scores at that angle / same stat over all angles), with the brick being
   judged left out (leave-one-brick-out), stat = p90 or median. Compared with the single threshold on the same views."""
import glob, re, sys, os
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight
sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
os.environ["VISION_CONFIG"] = "/home/intel/physicalAIhack/data/detector_v2/vision_v2.toml"
from vision import config as vconfig
from vision.inspector import Inspector, brick_mask

V2 = Path("/home/intel/physicalAIhack/data/detector_v2")
cfg = vconfig.load(); cfg["models"]["patchcore"] = "/home/intel/physicalAIhack/models/patchcore_v5_tight_grey"
v5 = Inspector(cfg)
ANG = np.array([-97, -33, 32, 97])


def angle(f):
    r = int(re.search(r"roll([+-]\d+)", Path(f).name).group(1))
    i = int(np.argmin(np.abs(ANG - r)))
    return i if abs(ANG[i] - r) <= 7 else None


def score(f):
    rgb = tight(cv2.imread(str(f)), 330, True)[0]
    m = brick_mask(rgb)
    a = cv2.resize(np.asarray(v5._patchcore(rgb)[1], np.float32).squeeze(), m.shape[::-1])[m]
    return np.sort(a)[-max(1, a.size // 100):].mean() - np.median(a)


def rounds(files):
    g = {}
    for f in files:
        if angle(f) is not None:
            g.setdefault(Path(f).name.split("_")[0], []).append(f)
    return g


held = [V2 / "raw/good" / p.name for p in (V2 / "patchcore_v3/test/good").glob("*.png")]
good = rounds(held) | rounds(glob.glob(str(V2 / "test_raw/good/*.png")))
bad = rounds(glob.glob(str(V2 / "test_raw/marked/*.png")))
bad["dot brick"] = rounds(glob.glob(str(V2 / "raw/marked/*.png")))["1205-174905"]
INVISIBLE, SHAPE = "1205-235743", "1205-234916"
S = {str(f): score(f) for fs in list(good.values()) + list(bad.values()) for f in fs}
A = {str(f): angle(f) for fs in list(good.values()) + list(bad.values()) for f in fs}
assert all(len(fs) == 4 for fs in list(good.values()) + list(bad.values())), "every brick should have 4 views"

print("good scores per view, all good bricks (median / p90 / max):")
for i in range(4):
    v = np.array([S[f] for fs in good.values() for f in map(str, fs) if A[f] == i])
    print(f"  {ANG[i]:+d}°: n={len(v):2d}  {np.median(v):.3f} / {np.percentile(v, 90):.3f} / {v.max():.3f}")


def thresholds(exclude, stat):
    v = [(A[f], S[f]) for k, fs in good.items() if k != exclude for f in map(str, fs)]
    al = np.array([s for _, s in v])
    return [0.24 * stat(np.array([s for a, s in v if a == i])) / stat(al) for i in range(4)]


real = [k for k in bad if k not in (INVISIBLE, SHAPE)]
p90 = lambda x: np.percentile(x, 90)
for name, stat in (("one threshold 0.24", None), ("per-view, p90", p90), ("per-view, median", np.median)):
    def brick(k, fs, is_good):
        t = [0.24] * 4 if stat is None else thresholds(k if is_good else None, stat)
        return max(S[str(f)] / t[A[str(f)]] for f in fs)
    G = {k: brick(k, fs, True) for k, fs in good.items()}
    B = {k: brick(k, fs, False) for k, fs in bad.items()}
    print(f"\n{name}: good rejected {sum(v >= 1 for v in G.values())}/{len(G)}, defects caught "
          f"{sum(B[k] >= 1 for k in real)}/{len(real)}, worst good {max(G.values()):.2f}, weakest defect "
          f"{min(B[k] for k in real):.2f}, gap {min(B[k] for k in real) / max(G.values()):.2f}")
    if stat is not None:
        print("   thresholds (all good):", " ".join(f"{a:+d}°={t:.3f}" for a, t in zip(ANG, thresholds(None, stat))))
    print("   good >= 0.9:", {k: round(float(v), 2) for k, v in G.items() if v >= 0.9})
    print("   defects < 1.1:", {k: round(float(B[k]), 2) for k in real if B[k] < 1.1})
