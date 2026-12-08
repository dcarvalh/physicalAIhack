# Export on a Mac, run on the Intel laptop

Peter, 5 Dec 2026 ~19:30. OpenVINO IR files (`model.xml` + `model.bin`) are portable: you can convert on macOS
and compile on the laptop. Compiling for NPU/GPU, `bench.py`, `telemetry.py` and thresholds must happen on the laptop.

## Can Physical AI Studio import a model made elsewhere?

Only a **Studio policy package**. Checked in the Studio source (`open-edge-platform/physical-ai-studio`, main of
4 Dec, `services/model_import_service.py`):

- It needs `exports/<backend>/manifest.json` with `"format": "policy_package"`, a `policy.name` in
  `act, smolvla, pi05, rldx1, molmoact2, xr0`, and the artifact the manifest names (for example `openvino/model.xml`).
  A full model folder also needs `model.ckpt`.
- Commands: `physicalai-studio models import-dir` (a folder) and `physicalai-studio hf model import` (a Hub repo
  in Studio's own export format). Run `physicalai-studio models --help` on the laptop first: an older install may not
  have them.
- **PatchCore and YOLO cannot go into Studio.** They are not policies. They run in our sort loop through
  `src/vision/inspector.py` (plain OpenVINO, NPU, static input).

## Policies (SmolVLA / ACT / Pi0.5): nothing to do on the Mac

Studio's Modal jobs already export OpenVINO (`export_backends: ["torch","openvino"]`) and download the result to the
laptop at `~/.local/share/physicalai/models/<model id>/exports/openvino`. Studio runs them on the device you choose.
Rules: FP16, no INT8 on a policy, set the device to `GPU` explicitly (never AUTO).

Mike's full loop `src/vla/sort_cycle.py` loads an export folder directly (physicalai `InferenceModel`), so for the
demo Studio import is optional: copy `exports/openvino` to the laptop and pass `--pick-model <dir>/exports/openvino`.

To move a Studio model from one laptop to another (for example David's to the demo laptop):

```bash
STUDIO=~/physical-ai-studio/application/backend/.venv/bin/physicalai-studio
$STUDIO models import-dir --source-dir ~/Downloads/<model id> \
  --project-id a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b \
  --dataset-id f8dbe076-348c-4fc9-b123-543997916164 \
  --model-name smolvla_pick_2cam_v1
# dataset: pick_2cam f8dbe076-...; place_2cam 4c2c41ae-a943-... (see docs/STUDIO_TRAINING_HANDOFF.md)
```

Check it offline on the laptop: `EXP=<model dir>/exports/openvino $PY -I src/vla/check_studio_export.py GPU 0 1`.

A policy trained outside Studio (`src/vla/modal_train.py`, plain LeRobot) has no manifest, so Studio can't import it.
Run it with `src/vla/run_policy.py` instead (LeRobot + torch XPU on the iGPU), not through Studio.

## PatchCore (+ YOLO-cls) on the Mac

Worth it only when the laptop is busy with the arm: the PatchCore fit is ~5 min on the laptop CPU anyway.
The good crops must be real photos from the laptop's inspection camera.

1. **Laptop:** collect and prepare crops (`src/vision/collect_sweep.py`, or steps 1 to 3 of `src/vision/README.md`), then note versions:
   `~/anomalib-env/bin/pip freeze | grep -iE "^(anomalib|openvino|torch)=="`.
2. **Copy** `data/patchcore/` from the laptop repo to the same path in the Mac repo (USB stick, AirDrop or `scp -r`).
3. **Mac:** make a matching env. The OpenVINO version must not be newer than the laptop's.
   ```bash
   python3.12 -m venv ~/anomalib-env
   ~/anomalib-env/bin/pip install "anomalib==<laptop>" "openvino==<laptop>" "torch==<laptop>" opencv-python numpy
   cd <repo> && PYTHONPATH=src ~/anomalib-env/bin/python -m vision.train_patchcore --ratio 0.01
   ```
   It fits on CPU and writes a static 1x3x256x256 FP16 IR to `models/patchcore/` (with the Anomalib
   dynamic-export fix and a direct-conversion fallback).
4. **Mac:** check the IR: `~/anomalib-env/bin/python src/vision/check_ir.py models/patchcore/model.xml --laptop-ov <laptop version>`.
   It must say `OK` (static input, FP16 weights, version not newer than the laptop's, one CPU inference).
5. **Copy** `models/patchcore/` (and `models/yolo_cls/` if you trained it) back to the laptop repo.
6. **Laptop:**
   ```bash
   PYTHONPATH=src python src/vision/check_ir.py models/patchcore/model.xml --device NPU
   PYTHONPATH=src python -m vision.calibrate        # redo the threshold: NPU FP16 scores differ a little from the Mac's CPU
   PYTHONPATH=src python -m vision.bench_inspect    # NPU p50 over 50 ms -> retrain with --ratio 0.005
   ~/openvino-tools/bench.py models/patchcore/model.xml   # energy per inference for the slide
   ```
   Delete `models/patchcore/cache/` after copying a new IR, so the NPU recompiles.

YOLO11n-cls works the same way: `~/yolo-env/bin/python -m vision.train_yolo --epochs 30` on the Mac (pin
`openvino` to the laptop's version in `~/yolo-env`), then steps 4 to 6 with its `model.xml`.

## Decision 5 Dec 20:36: SmolVLA for pick and place

The judges told Peter SmolVLA is more impressive than ACT. So SmolVLA runs both pick and place; ACT is only a backup if
SmolVLA is too slow on the arm.

- **Device:** iGPU (`GPU`), FP16, set explicitly (never AUTO). Earlier measured ~1.9 s per chunk, so compute the next
  chunk while the arm runs the current one (async), as in `/openvino/async_policy.py` from the playbook.
- **Compression:** Studio model page → formats → **Optimize** → **Optimize to INT8**
  (or `curl -X POST localhost:7860/api/models/<model id>/optimize`). This is NNCF `INT8_SYM` **weight-only**
  compression, saved as a separate `int8` variant; the FP16 original stays. Never use full INT8 (weights + activations)
  on a policy: 27-38 deg joint drift at Junction.
- **Check before arm use:** compare FP16 and INT8 error per joint and ms per chunk offline:
  `EXP=<model dir>/exports/openvino[/variants/int8] $PY -I src/vla/check_studio_export.py GPU 0 1`
  (the `variants/int8` path is from Studio's code, not yet seen on the laptop). Use INT8 only if its error is about the same.
- **Pitch:** FP16 vs INT8 ms per chunk on the iGPU, with PatchCore on the NPU at the same time, plus J per brick.
