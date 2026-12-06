"""Count good/bad verdict flips of detector v5 on a device vs the full model on the CPU, on the loop's saved views.

Run from the main checkout (models/ and runs/ live there), with the loop's python:
  cd ~/physicalAIhack
  ~/physical-ai-studio/application/backend/.venv/bin/python docs/efficiency_20261205/detector_v5_npu/check_flips.py [NPU|GPU]
`--whole` scores the whole model on the device instead of the split (shows why the split exists).
"""
import glob
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import vision.detector_v5 as d5  # noqa: E402

args = [x for x in sys.argv[1:] if not x.startswith("--")]
dev = (args[0] if args else "NPU").upper()
cpu = d5.V5Inspector(device="CPU")
other = d5.V5Inspector(device=dev)
if "--whole" in sys.argv:   # the whole model on the device, no split
    from vision.inspector import compile_static
    import openvino as ov
    other.inner.patchcore, _ = compile_static(ov.Core(), d5.MODEL / "model.xml", dev, d5.SIZE, unclamped=True)
    other.inner.devices = {"patchcore": f"{dev} whole model"}
print("reference", cpu.inner.devices, "| tested", other.inner.devices)

files = sorted(glob.glob(str(ROOT / "runs/sort*/*/frames/*roll*.png")))
flips, diffs, bad, t_cpu, t_dev = 0, [], 0, [], []
for f in files:
    bgr = cv2.imread(f)
    roll = float(re.search(r"roll([+-]\d+)", f).group(1))
    s = time.perf_counter(); a = cpu.run_frame(bgr, roll)[1]; t_cpu.append((time.perf_counter() - s) * 1e3)
    s = time.perf_counter(); b = other.run_frame(bgr, roll)[1]; t_dev.append((time.perf_counter() - s) * 1e3)
    bad += a.outcome == "bad"
    diffs.append(abs(a.score - b.score))
    if a.outcome != b.outcome:
        flips += 1
        print(f"FLIP {Path(f).name}: CPU {a.score:.3f} {a.outcome}, {dev} {b.score:.3f} {b.outcome}, thr {a.threshold:.3f}")
print(f"views {len(files)} (bad on CPU {bad}), flips {flips}, max |score diff| {max(diffs):.4f}; "
      f"ms/view: {dev} {np.median(t_dev):.0f}, CPU {np.median(t_cpu):.0f}")
