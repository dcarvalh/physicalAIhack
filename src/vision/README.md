# Defect inspection (PatchCore + YOLO on OpenVINO)

Plugs into the classic sorter's inspector hook. PatchCore (Anomalib, Intel) flags anything unusual and draws a
heatmap. A YOLO11n classifier names the defect. Both run on the NPU with static input shapes. They must agree,
otherwise the brick is "uncertain", which goes to the bad plate until the sorter has a re-inspect step.

```toml
# src/classic/station.toml (or your local copy)
inspector = "vision.inspector:inspect"
```

Settings: `src/vision/vision.toml`. Put station values in `src/vision/vision.local.toml` (gitignored), or point
`VISION_CONFIG` at a file. Keep `[crop] inspection_xyz` equal to `inspection_xyz` in station.toml.

## Run order on the laptop

Run every command from the repo root with `PYTHONPATH=src`.

| Step | Command | Time |
|---|---|---|
| 0. Fixed light at the inspection point; white card behind it | | 10 min |
| 1. Lock the camera and check the crop | `python -m vision.collect --serial <inspection D415> --lock --calibration src/classic/local-cameras.json` | 5 min |
| 2. Collect: ~200 good (every colour, all 4 grasp directions, press `b` for bursts while wrist_roll turns), ~100 marked, ~20 empty | same window: `g`/`m`/`e`, space, `b` | 30 min |
| 3. Crop and split (most recent 20% held out) | `python -m vision.prepare [--sim <isaac renders with good/ defect/>]` | 1 min |
| 4. PatchCore: fit on CPU, export static IR, set threshold | `~/anomalib-env/bin/python -m vision.train_patchcore --ratio 0.01` | 5 min |
| 5. YOLO11n-cls: train, export OpenVINO | `~/yolo-env/bin/python -m vision.train_yolo --epochs 30` | 15-30 min |
| 6. Threshold + combined accuracy on held-out real crops | `python -m vision.calibrate` | 1 min |
| 7. Latency per device | `python -m vision.bench_inspect` (energy: `~/openvino-tools/bench.py models/patchcore/model.xml`) | 2 min |
| 8. Switch the sorter's inspector and run | see the toml line above | |

Envs: Anomalib is in `~/anomalib-env`. For YOLO, `python3 -m venv ~/yolo-env && ~/yolo-env/bin/pip install ultralytics openvino`.
The inspector itself only needs `openvino`, `opencv` and `numpy`.

Decision point: if the PatchCore NPU p50 is over 50 ms, retrain with `--ratio 0.005`, else set `device = "GPU"`.

Every decision is logged to `runs/inspect/decisions.jsonl` with scores, probabilities and latency per model,
plus a heatmap JPEG: use them for the demo and the efficiency slide.

## Camera tips (from the Junction 2026 teams)

- Lock exposure and white balance (Ricotta Pi). Auto exposure is the main cause of PatchCore false alarms.
- Bring the brick close to the inspection camera. At ~42 cm a Duplo brick is only ~45 px wide at 640x480:
  move `inspection_xyz` to ~20-25 cm from the lens (keep the camera where it is for table depth).
- Gripper fingers in the view are fine if they are in the good photos too. NightShift's extra angles failed because
  the fingers hid the brick.
- One view missed most marks for Brick Inspection Cell (7 of 26); three views caught 24 of 26.

## Tests

```bash
PYTHONPATH=src python -m unittest -v vision.tests.test_vision
```

Stand-in OpenVINO models, no camera or training. Also checked end to end in the MuJoCo sim on `add-classic`
(5 Dec 02:45): the hook loads, crops around the projected inspection point, logs and returns a route.

Decision rule and NPU compile approach adapted from Ahmed Berrada's brick-sorter (MIT licence):
https://github.com/Ahmed-Berrada/brick-sorter
