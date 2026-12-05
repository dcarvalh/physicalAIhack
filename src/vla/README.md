# VLA pipeline: Studio data → cleaned dataset → Modal training → real SO-101

This pipeline prepares data, trains policies, and runs checkpoints for SmolVLA, Pi0.5, ACT, Galaxea G0.5,
and NAT VLA 450M. The original `present` dataset has 25 episodes.

```
Studio dataset ──prepare_dataset.py──▶ ~/vla-data/<name> ──modal_train.py──▶ Modal volume vla-runs
 (1280x720 AV1,                      (640x360, renamed cams,       (lerobot-train, GPU per policy)
  "overhead camera " etc.)            idle trimmed, stats)                     │ ::fetch
                                                                               ▼
                                  run_policy.py ◀── ~/vla-runs/<run>/checkpoints/<step>/pretrained_model
                                  (SO-101 + 3 cameras, same resize, iGPU via torch XPU)
```

Use Studio's Python for dataset preparation and for the original three policies (LeRobot 0.7.0 and torch XPU):
`PY=~/physical-ai-studio/application/backend/.venv/bin/python`.
Modal CLI without installing anything: `M="uvx --from modal>=1.6.3,<2 modal"`.

## 0. One-time setup (Peter)
1. `$M setup`: browser login, writes `~/.modal.toml`. Studio's own Modal target uses the same token.
2. Pi0.5 only: accept the licence of `google/paligemma-3b-pt-224` on Hugging Face (and `lerobot/pi05_base` if it
   asks), then `$M secret create huggingface HF_TOKEN=hf_...`. SmolVLA and ACT don't need a token.

## 1. Prepare the data (local, about 12 min for 25 episodes)
```
$PY src/vla/prepare_dataset.py --src present --name present_v1
# later, both datasets in one, dropping bad episodes:
$PY src/vla/prepare_dataset.py --src present place --name sort_v1 --exclude "present:3,7;place:0"
```
Preprocessing steps:
- **Camera keys** are renamed: `overhead camera ` (trailing space!) → `overhead`, `end effector cam` → `wrist`,
  `table side camera` → `side`.
- **Resize** to 640x360 by default (`--size`), area interpolation, no crop. `common.resize_frame` is also applied
  to every live frame in `run_policy.py`. SmolVLA pads to 512² and Pi0.5 to 224² internally; ACT sees 640x360.
- **Idle trim:** frames before the first motion are dropped (5 kept), and the still hold at the end is capped
  at 30 frames (1 s). The recordings had 0–130 idle frames at the start and about 90 at the end.
- **Episode filter:** `--exclude`, plus `--min-frames` (60) after trimming.
- **Stats** are recomputed, including the q01/q99 quantiles that Pi0.5 uses. The output is
  `prep_report.json`, recording what was kept and trimmed per episode.
- **Training-time augmentation:** LeRobot's image transforms (brightness, contrast, saturation, hue,
  sharpness, small affine) are on by default; `--no-augment` turns them off.

## 2. Train on Modal
```
$M run --detach src/vla/modal_train.py::main --policy smolvla --dataset present_v1     # L40S, 10k steps, bs 64
$M run --detach src/vla/modal_train.py::main --policy pi05    --dataset present_v1     # H100, 3k steps, bs 32
$M run --detach src/vla/modal_train.py::main --policy act     --dataset present_v1     # L40S, 20k steps, bs 32
$M run --detach src/vla/modal_train.py::main --policy g05     --dataset present_v1     # H100, 3k steps, bs 4
$M run --detach src/vla/modal_train.py::main --policy nat_vla --dataset present_v1     # L40S, 10k steps, bs 8
```
The dataset is uploaded to the Modal volume `vla-data` the first time (`--reupload` to replace it). Runs go to
volume `vla-runs/<policy>_<dataset>_<MMDD-HHMM>`; base weights are cached in volume `vla-hf-cache`.
Overrides include `--steps`, `--batch-size`, `--gpu`, `--cpu`, `--memory` (MiB), `--num-workers`,
`--run-name`, `--save-every`, and `--extra "--policy.optimizer_lr=5e-5"`.
Resume: `--resume --run-name <run>`.

Training passes the camera slot map as `--rename_map`. The runner reads the same map from `vla_meta.json`.

| Station camera | SmolVLA | Pi0.5 | G0.5 | NAT VLA |
|----------------|---------|-------|------|---------|
| overhead | camera1 | base_0_rgb | exterior | overhead |
| wrist | camera2 | left_wrist_0_rgb | wrist_right | wrist |
| side | camera3 | right_wrist_0_rgb | | side |

- G0.5 starts from `lerobot/g05_so101`. It uses overhead and wrist RGB and leaves the optional left-wrist slot
  empty. Training uses the task text and recorded absolute joint targets in the station's normalized units.
  The dataset supplies the normalization statistics. The default runtime uses System 1 (direct actions).
  The weights and derived checkpoints use the [non-commercial G0.5 Community License](https://huggingface.co/lerobot/g05_so101#license).
- NAT VLA starts from `ahad-j/nat-vla-450m` and uses the cameras in the dataset. Fine-tune it to save the station's
  camera configuration and normalization statistics. The weights use the [LFM Open License v1.0](https://huggingface.co/ahad-j/nat-vla-450m#license).

Watch: `$M app logs physicalaihack-vla` or the Modal dashboard. List: `$M run src/vla/modal_train.py::runs`.
Fetch the final checkpoint (or `--step 005000`):
`$M run src/vla/modal_train.py::fetch --run-name <run>` → `~/vla-runs/<run>/checkpoints/<step>/pretrained_model`.

## 3. Run on the robot
Close any Studio runtime/teleop session first (it holds the arm port and cameras; Studio itself can keep running).

For G0.5 or NAT VLA, create a separate environment for each model. Install the same LeRobot build as training.
The [LeRobot installation guide](https://huggingface.co/docs/lerobot/v0.7.0/en/installation) gives the PyTorch
options for your device.

```bash
# G0.5
uv venv --python 3.12 ~/.venvs/physicalaihack-g05
PY=~/.venvs/physicalaihack-g05/bin/python
uv pip install --python "$PY" 'lerobot[dataset,feetech,g05]==0.7.0' pyrealsense2

# NAT VLA 450M
uv venv --python 3.12 ~/.venvs/physicalaihack-nat-vla
PY=~/.venvs/physicalaihack-nat-vla/bin/python
uv pip install --python "$PY" \
  'lerobot[dataset,feetech,nat_vla] @ git+https://github.com/huggingface/lerobot.git@e5be0c16be1df4ae004abb4167842a7456c4cd54' \
  pyrealsense2
```

Use the fine-tuned `pretrained_model` directory and the `vla_meta.json` that `fetch` saves above it.
Replay one recorded episode before a dry run. Use `--device cuda` on an NVIDIA host.

```
M=~/vla-runs/<run>/checkpoints/<step>/pretrained_model
$PY src/vla/run_policy.py --model $M --replay ~/vla-data/present_v1 --episode 0   # offline, no hardware
$PY src/vla/run_policy.py --model $M --dry-run --duration 10 --save-frames /tmp/live  # no motion
$PY src/vla/run_policy.py --model $M --duration 40                                  # real
```
- Follower found by USB serial 5B8E115559, `use_degrees=False`: Studio records normalized units (−100..100,
  gripper 0..100; same formula as LeRobot). It uses the LeRobot calibration `follower` (= calibrations/stable).
- Cameras are opened like Studio did, at 1280x720@30: overhead D415 as V4L2 (`/dev/v4l/by-id/*344223022170-video-index0`),
  wrist `USB2.0_CAM1` as MJPG, side D415 via librealsense serial 243722061698. Then each frame is resized like
  the training data.
- Safety: arm joints may move at most 20 normalized units per step toward the target (`--max-relative-target`;
  demos stay under 25). The gripper is uncapped so it can squeeze. Ctrl+C stops; torque stays on, so the arm
  holds its pose (`--release-torque` to go limp).
- Device: `auto` = Intel iGPU (torch XPU) when available. Sync inference: the arm pauses briefly while a new
  chunk is computed. `--n-action-steps 25` re-plans more often.
- Start pose: `$PY src/vla/move_to_start.py` moves the arm slowly (8 s, smoothstep) to the median start pose of
  the demos (pan −11, lift −30, elbow 23, wrist flex 70, roll −4, gripper 30; `--dataset DIR` recomputes it).
  The gripper keeps its grip while the arm moves and opens at the end. `run_policy.py --return-to-start`
  does the same after a run; it is skipped on Ctrl+C and in dry runs.
- `--record [out.mp4]` writes all cameras side by side (the 640x360 frames the policy sees, 1920x360 total,
  at the control rate, with time/mode/task overlay) to one MP4; without a path it goes to
  `~/vla-rollouts/<run>_<MMDD-HHMMSS>.mp4`. Encoding runs in a background thread.
- Task: the first task of the training set by default; `--task "place the brick on the green plate"`.

Checked 2026-12-05: the whole chain was run on a 2-episode subset with ACT (4 CPU steps) and SmolVLA (2 CPU
steps), from the exact Modal train command to replay on XPU, then a dry run on the real arm and cameras.
The live resized frames match the training frames.
iGPU (XPU) latency per new action chunk (trained models, 3 cameras): ACT ~1.0 s (chunk 100), SmolVLA ~1.9 s, Pi0.5 ~1.5 s (chunk 50; loads in 76 s); queued steps
~14 ms. First call ~3–11 s (warm-up is done before the clock starts).

## Known gaps / next steps
- Pi0.5 on the iGPU in PyTorch is slow (Ricotta Pi: 8 s/chunk on CPU, 105 ms only after an OpenVINO export).
  If XPU PyTorch is too slow, export with Studio's physicalai OpenVINO path or train Pi0.5 through Studio's
  Modal target (which exports OpenVINO; set `PHYSICALAI_MODAL_GPU` to ≥40 GB).
- No async/RTC inference yet (`lerobot-rollout --inference.type=rtc` can't apply our resize as-is).
- Episodes don't start from a fixed home pose; bring the arm near a typical start pose before running.
