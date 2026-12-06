# New defect detector (5-6 Dec 2026; v5 is now the default)

Copy of the code and settings of the new PatchCore detectors, built on the robot laptop beside the frozen MVP
(tag `mvp-v1`; the MVP inspector in `src/vision` and `models/patchcore` is unchanged).

- `v5_tools/`: scripts of the best version so far, v5 tight + grey crop (from `models/patchcore_v5_tight_grey/tools/`).
  `score_pv.py` scores the latest round of a `collect_sweep` folder.
- `configs/v5_tight_grey_decision.json`: v5 crop, score rule (top 1% minus median, on the brick) and per-view
  thresholds by wrist roll (-97: 0.277, -33: 0.183, +32: 0.250, +97: 0.237). Offline: 11/11 visible defects, 2/20 good rejected.
- `configs/*_metadata.json`: threshold/metadata of each trained version (v2 to v6); `vision_v2.toml`: v2 config.

Not in git (public repo): model weights (`models/patchcore_v*`) and photos (`data/detector_v*`); they stay on the
robot laptop. v5 is the sort loop's default detector (`patchcore_v5`, code in `src/vision/detector_v5.py`, NPU backbone +
CPU search); the frozen MVP detector is still selectable with `./sort --detector mvp`.
The scripts use absolute paths of the robot laptop (`/home/intel/physicalAIhack/...`).
