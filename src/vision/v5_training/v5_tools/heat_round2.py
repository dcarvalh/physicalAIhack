"""Heatmap sheet for one round: row 1 crop + brick outline (green) + hottest 1% (red), row 2 map (fixed 0..0.5)."""
import sys, os
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight
sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
os.environ["VISION_CONFIG"] = "/home/intel/physicalAIhack/data/detector_v2/vision_v2.toml"
from vision import config as vconfig
from vision.inspector import Inspector, brick_mask

lab, st = sys.argv[1], sys.argv[2]
d = Path(sys.argv[3]) / lab
cfg = vconfig.load(); cfg["models"]["patchcore"] = "/home/intel/physicalAIhack/models/patchcore_v5_tight_grey"
ins = Inspector(cfg)
top, bot = [], []
for f in sorted(d.glob(f"{st}_*.png")):
    rgb = tight(cv2.imread(str(f)), 330, True)[0]
    m = brick_mask(rgb)
    a = cv2.resize(np.asarray(ins._patchcore(rgb)[1], np.float32).squeeze(), (256, 256))
    v = a[m]
    s = np.sort(v)[-max(1, v.size // 100):].mean() - np.median(v)
    hot = m & (a >= np.sort(v)[-max(1, v.size // 100)])
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(bgr, cs, -1, (0, 255, 0), 1)
    bgr[hot] = (0, 0, 255)
    cv2.putText(bgr, f"{f.name[12:16]} score {s:.3f}", (5, 18), 0, 0.5, (0, 0, 0), 2)
    h = cv2.applyColorMap((np.clip(a / 0.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    top.append(bgr); bot.append(cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.4, h, 0.6, 0))
out = Path(__file__).parent / f"heat_{st}.jpg"
cv2.imwrite(str(out), np.vstack([np.hstack(top), np.hstack(bot)]))
print(out)
