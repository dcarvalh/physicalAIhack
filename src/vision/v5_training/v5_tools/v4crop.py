"""Detector v4 preprocessing (idea 1): a fixed-size box centred on the brick instead of the fixed 440 px box,
optionally greying out everything outside the brick outline. Offline only; the MVP code is not changed.

The brick is found exactly as at run time: vision.inspector.brick_mask on the 440 px box [470,75,440,440]
resized to 256 (same call the sort loop makes), then mapped back to full-frame pixels."""
import sys
import cv2
import numpy as np

sys.path.insert(0, "/home/intel/physicalAIhack/.claude/worktrees/collect-sweep-match-pick/src")
from vision.inspector import brick_mask   # noqa: E402
from vision.crop import cut               # noqa: E402

BOX = (470, 75, 440, 440)   # the MVP inspection crop (poses.json)
SIZE = 256                  # network input
GREY = 128


def locate(bgr: np.ndarray):
    """Brick bbox (x, y, w, h) in full-frame pixels, or None."""
    x0, y0, s, _ = BOX
    rgb = cv2.cvtColor(cut(bgr, BOX, SIZE), cv2.COLOR_BGR2RGB)
    m = brick_mask(rgb)
    if m is None:
        return None
    ys, xs = np.nonzero(m)
    k = s / SIZE
    return (x0 + xs.min() * k, y0 + ys.min() * k, (xs.max() - xs.min() + 1) * k, (ys.max() - ys.min() + 1) * k)


def tight(bgr: np.ndarray, side: int, grey: bool, grow: int = 8):
    """RGB SIZE x SIZE crop of a side x side box centred on the brick (+ greyed background if grey).
    Returns (rgb, found). Without a brick: centre of the MVP box, no grey-out."""
    b = locate(bgr)
    if b is None:
        cx, cy = BOX[0] + BOX[2] / 2, BOX[1] + BOX[3] / 2
    else:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    box = (int(round(cx - side / 2)), int(round(cy - side / 2)), side, side)
    rgb = cv2.cvtColor(cut(bgr, box, SIZE), cv2.COLOR_BGR2RGB)
    if grey and b is not None:
        m = brick_mask(rgb, grow_px=grow)
        if m is not None:
            rgb = rgb.copy()
            rgb[~m] = GREY
    return rgb, b is not None
