# src/vision: defect detection

PatchCore (Anomalib) learns only what good bricks look like and scores anything different. We have no defect
training data, so the model needs none. The sort loop photographs the held brick with the side D415 at 4 wrist rolls
(−98°, −33°, +33°, +98°), and the worst view decides: good goes to the green plate, defect to the blue plate.

## How v5 works, in simple words

**PatchCore's base idea:** it cuts photos of good bricks into small patches and keeps them as a memory of "normal".
For a new photo, it compares each patch with that memory. The result is a heatmap: how unusual each spot is.

**One view (one wrist angle):**

```
side D415 photo
 → look only inside the fixed search box [470, 75, 440, 440]
 → segment the brick: strongly coloured pixels (HSV saturation > 70, value > 40) → largest group, outline filled
 → cut a fixed-size square (330 px) centred on the brick → resize to 256 x 256
 → every pixel that is not brick → grey 128
 → PatchCore (input: 1 x 3 x 256 x 256 RGB, values 0..1) → heatmap
 → score = mean of the hottest 1 % of the heatmap on the brick − the median on the brick
 → score >= this angle's threshold → this view is bad
```

**Whole brick:** 1 or more bad views → defect (blue plate). Otherwise → good (green plate).

**Why each step:**
- **Segmentation by colour, not an AI model:** the bricks are strongly coloured; the wall, the white gripper and the
  black camera board are not. It is fast and needs no training. A box around the brick pixels gives its centre.
- **Fixed-size square, not the brick's box:** the box size changes with the angle and the grip. Resized to 256, the
  brick would look bigger or smaller each time, and PatchCore would see that as unusual. The fixed square keeps the
  scale the same; only its position follows the brick. No colour or contrast change: only the resize.
- **Grey background:** this changes what PatchCore sees, so it changes the heatmap. Before, the gripper and the
  wall made the heatmap hot on good bricks.
- **Hottest 1 %, not the single hottest pixel:** one pixel can be hot by noise or a reflection; a real mark covers
  many pixels.
- **Minus the median:** a less common colour or different light makes the whole brick a bit unusual, but evenly. A
  mark makes one spot much more unusual than the rest of the same brick. The score measures that difference.
- **Threshold per angle:** light and shape look different from each angle.

**The heatmap on the dashboard** (`overlay()` in `inspector.py`): PatchCore's own map, not changed. For display only,
it is stretched to 0..1 per image, coloured (blue = normal, red = most unusual), blended 55 % photo + 45 % colour,
with a green outline on the brick mask. The colours are relative to each image, so a good brick also shows some red:
the score against the threshold decides, not the colour.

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
