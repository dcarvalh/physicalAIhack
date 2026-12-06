# src/vision: defect detection

PatchCore (Anomalib) learns only what good bricks look like and scores anything different. We have no defect
training data, so the model needs none. The sort loop photographs the held brick with the side D415 at 4 wrist rolls
(−98°, −33°, +33°, +98°), and the worst view decides: good goes to the green plate, defect to the blue plate.

## Detector in the loop: PatchCore v5 (`detector_v5.py`, default `patchcore_v5`)

- **Model.** `models/patchcore_v5_tight_grey` (not in git). It was trained on 340 photos of good bricks.
  `decision.json` in that folder holds the crop, the score rule and the thresholds.
- **Crop.** The brick is found inside the box `[470, 75, 440, 440]` of the 1280x720 frame and cut out as a 330 px
  square around it. Everything outside the brick outline is set to grey 128, so the gripper and the wall don't count.
- **Score per view.** The mean of the top 1 % of the anomaly map on the brick, minus its median. Each roll has its own
  threshold: −98° 0.277, −33° 0.183, +33° 0.250, +98° 0.237. The thresholds were set from good photos only.
- **Device.** The model is split (`SplitPatchCore`): the backbone runs on the NPU and the memory-bank search runs on
  the CPU in FP32. Run whole on the NPU in FP16, the model flipped 276 of 344 verdicts. The split flips 0 and takes
  37–47 ms per view, ~65 ms in the loop with crop and mask.
  `./sort --detector-device GPU|CPU` or `--detector-cpu` changes the device. Details:
  [DETECTOR_V5_NPU.md](../../docs/efficiency_20261205/DETECTOR_V5_NPU.md).
- **Accuracy (offline).** It caught 11/11 visible defects and rejected 2/20 good bricks; the MVP detector caught 7/11
  and rejected 0/20. It misses marks hidden under the gripper fingers.

Research copies of the v5 scripts and configs: [research/new_detector](../../research/new_detector/README.md).

## MVP detector (`inspector.py`, `patchcore_v1`, frozen)

`models/patchcore` is the detector of tag `mvp-v1`, frozen read-only. It scores the full 440 px crop and takes the
highest anomaly value inside the brick mask, with one threshold of 0.635 for every view. Settings are in
`vision.toml` (`[decision] score = "brick"`). `./sort --detector mvp` selects it. The optional YOLO classifier
(`train_yolo.py`) was never trained, so it runs as PatchCore only.

## Tools

Run from the repo root with `PYTHONPATH=src` and Studio's venv python.

| Tool | What |
|---|---|
| `collect_sweep.py --label good\|marked\|empty` | arm holds a brick at the inspect pose and turns the wrist; saves one 1280x720 frame per angle (locked camera) |
| `prepare.py`, `train_patchcore.py`, `calibrate.py` | crop and split the photos, fit PatchCore and export a static OpenVINO IR, set the threshold (`~/anomalib-env`) |
| `rescore.py runs/sort/<run>/frames` | re-score a real run's saved frames offline (no arm) |
| `check_v5_device.py` | v5 verdicts on CPU vs NPU/GPU, flip count |
| `bench_inspect.py` | latency per device |

Camera lessons: lock exposure and white balance (the loop runs `src/vla/lock_cameras.sh`), keep the brick ~13–15 cm
from the lens, and train on photos taken exactly like the loop takes them.

Tests: `PYTHONPATH=src python -m unittest -v vision.tests.test_vision`.
