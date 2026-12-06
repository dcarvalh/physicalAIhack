"""Build data/detector_v4/<variant>/{train/good,test/good,test/marked} with the v3 split (same photo names)."""
import glob, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).parent))
from v4crop import tight

V2 = Path("/home/intel/physicalAIhack/data/detector_v2")
OUT = Path("/home/intel/physicalAIhack/data/detector_v4")
SIDE = 330
for variant, grey in (("tight", False), ("tight_grey", True)):
    n = {}
    for split in ("train/good", "test/good"):
        dst = OUT / variant / split
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted((V2 / "patchcore_v3" / split).glob("*.png")):
            rgb, _ = tight(cv2.imread(str(V2 / "raw/good" / p.name)), SIDE, grey)
            cv2.imwrite(str(dst / p.name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            n[split] = n.get(split, 0) + 1
    dst = OUT / variant / "test/marked"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(V2 / "raw/marked/*.png"))):
        rgb, _ = tight(cv2.imread(f), SIDE, grey)
        cv2.imwrite(str(dst / Path(f).name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        n["test/marked"] = n.get("test/marked", 0) + 1
    print(variant, n)
