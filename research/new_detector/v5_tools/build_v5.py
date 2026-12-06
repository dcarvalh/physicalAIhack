"""v5 = v3 split + the 20 pink awkward-grip photos, in two preprocessings (old 440 crop, tight+grey 330)."""
import glob, shutil, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight, BOX
sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
from vision.crop import cut

V2 = Path("/home/intel/physicalAIhack/data/detector_v2")
OUT = Path("/home/intel/physicalAIhack/data/detector_v5")
pink = sorted(Path(f).name for f in glob.glob(str(V2 / "raw/good/1205-23*.png")))
assert len(pink) == 20, len(pink)
for variant in ("old", "tight_grey"):
    for split in ("train/good", "test/good", "test/marked"):
        (OUT / variant / split).mkdir(parents=True, exist_ok=True)
    src = V2 / "patchcore_v3" if variant == "old" else Path("/home/intel/physicalAIhack/data/detector_v4/tight_grey")
    for split in ("train/good", "test/good", "test/marked"):
        for p in (src / split).glob("*.png"):
            shutil.copy2(p, OUT / variant / split / p.name)
    for n in pink:
        bgr = cv2.imread(str(V2 / "raw/good" / n))
        img = cut(bgr, BOX, 256) if variant == "old" else cv2.cvtColor(tight(bgr, 330, grey=True)[0], cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(OUT / variant / "train/good" / n), img)
    print(variant, {s: len(list((OUT / variant / s).glob("*.png"))) for s in ("train/good", "test/good", "test/marked")})
