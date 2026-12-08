"""Score the latest round in <dir>/<label> with v5 + per-view thresholds (from decision.json), plus v5 0.24 and MVP."""
import json, re, sys, os
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight, BOX
sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
os.environ["VISION_CONFIG"] = "/home/intel/physicalAIhack/data/detector_v2/vision_v2.toml"
from vision import config as vconfig
from vision.inspector import Inspector, brick_mask, brick_score
from vision.crop import cut

M5 = "/home/intel/physicalAIhack/models/patchcore_v5_tight_grey"
PV = {int(k): v for k, v in json.load(open(f"{M5}/decision.json"))["per_view_thresholds"].items()}
d = Path(sys.argv[1])
st = sorted(p.name.split("_")[0] for p in d.glob("*.png"))[-1]
cfg = vconfig.load(); cfg["models"]["patchcore"] = M5
v5 = Inspector(cfg)
cfg = vconfig.load(); cfg["models"]["patchcore"] = "/home/intel/physicalAIhack/models/patchcore"
mvp = Inspector(cfg)
pv, one, old = [], [], []
for f in sorted(d.glob(f"{st}_*.png")):
    roll = int(re.search(r"roll([+-]\d+)", f.name).group(1))
    t = PV[min(PV, key=lambda a: abs(a - roll))]
    bgr = cv2.imread(str(f))
    rgb = tight(bgr, 330, True)[0]
    m = brick_mask(rgb)
    a = cv2.resize(np.asarray(v5._patchcore(rgb)[1], np.float32).squeeze(), m.shape[::-1])[m]
    s = np.sort(a)[-max(1, a.size // 100):].mean() - np.median(a)
    pv.append(s / t); one.append(s / 0.24)
    r = cv2.cvtColor(cut(bgr, BOX, 256), cv2.COLOR_BGR2RGB)
    old.append(brick_score(mvp._patchcore(r)[1], brick_mask(r)) / 0.635)
verdict = lambda xs: f"worst {max(xs):.2f}x -> {'DEFECT' if max(xs) >= 1 else 'good'}"
print(f"round {st}")
print("  v5 per-view : " + " ".join(f"{x:.2f}" for x in pv) + "  " + verdict(pv))
print("  v5 one 0.24 : " + " ".join(f"{x:.2f}" for x in one) + "  " + verdict(one))
print("  MVP         : " + " ".join(f"{x:.2f}" for x in old) + "  " + verdict(old))
