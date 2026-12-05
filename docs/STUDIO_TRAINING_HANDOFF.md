# Studio training handoff (pick + place)

David's laptop, 5 Dec 2026, ~16:50. Context for anyone (human or agent) picking this up.

## Decisions

- Train through **Physical AI Studio → Modal** (not our own `modal_train.py`): Studio exports OpenVINO, which the runtime needs.
- **Place = SmolVLA**, one model for both plates; the task text picks the plate ("place the brick on the green plate" / "place the brick on the blue plate"). The dataset is not split.
- **Pick = ACT** proposed (no task text needed, ~3 ms per chunk on the iGPU). Not started yet.
- **2 cameras only: overhead + wrist** ("overhead camera ", with the trailing space, and "end effector cam"). The side camera ("table side camera") is for inspection only, so PatchCore owns it at run time.
- **Videos at 640x360.** SmolVLA shrinks every image to 512x288 inside a 512x512 square anyway, so the model sees the same detail. Training at 720p with 3 cameras was limited by video decoding: 0.8 steps/s vs 3.7 steps/s now.
- Old Studio datasets are renamed `archive_*`, never deleted. Folder copies + Studio DB backup: `~/vla-recordings/studio_archive_20261205/`.

## Data

| Source (`~/vla-recordings/`) | Studio dataset | Episodes | Frames | Tasks |
|---|---|---|---|---|
| `pick` (3 cam, 720p) | `pick` | 53 | 10,882 | "pick up a brick" |
| `place` (3 cam, 720p) | `place` | 51 | 6,553 | 26 green, 25 blue |
| `pick_2cam` (2 cam, 360p) | `pick_2cam` **← train on this** | 53 | 10,882 | "pick up a brick" |
| `place_2cam` (2 cam, 360p) | `place_2cam` **← train on this** | 51 | 6,553 | 26 green, 25 blue |

How the 2-camera copies were made:

```bash
PY=~/physical-ai-studio/application/backend/.venv/bin/python   # has PyAV with libsvtav1 + lerobot
$PY -I src/vla/downscale_dataset.py ~/vla-recordings/place ~/vla-recordings/place_360p
$PY -I src/vla/drop_cameras.py ~/vla-recordings/place_360p ~/vla-recordings/place_2cam "table side camera"
src/vla/studio_import.sh ~/vla-recordings/place_2cam place_2cam "place the brick on the green plate"
```

Raw recordings are backed up on the Modal volume `vla-recordings-backup:/20261205-1557`.

## Studio IDs (project EWBN #3)

- Project `a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b`. Environment "Brick sorting station" `f04e7e6c-37e5-4bce-a8a0-e959134be098`.
- Modal remote trainer `2f3b705f-0228-413c-8957-fb117495574a` (healthy). Hugging Face token set. `lerobot/smolvla_base` access is granted.
- `place_2cam` `4c2c41ae-a943-48ab-bd6c-6312dd48e595`, `pick_2cam` `f8dbe076-348c-4fc9-b123-543997916164`.

## Training runs

| Job | Model | Data | Status |
|---|---|---|---|
| `1a6356c5…` | `smolvla_place_v1` (model `bcb90e24-821b-4af5-a1e2-b304e31f0047`) | `place` 3 cam 720p | Stopped at ~1k/9,300 steps with keep_checkpoints. Fallback only; can't be resumed with 2 cameras. |
| `06501901-0d98-4cd6-bca2-f0406a05a488` | `smolvla_place_2cam_v1` | `place_2cam` | **Running**, started 16:42. H100, batch 32, 50 epochs = 9,250 steps, 3.7 steps/s, ETA ~17:25, then exports torch + openvino. |
| `11f00deb-873f-4e29-92e7-e4e004a819c9` | `pi05_place_2cam_v1` | `place_2cam` | Queued ~16:55 (Peter), after the SmolVLA run. Pi0.5 full fine-tune, H200 (141 GB, to be safe on memory), batch 32, 20 epochs ≈ 3,700 steps, torch + openvino. |
| `3fb946d1-872f-4d8e-b652-262e6a663c37` | `pi05_pick_2cam_v1` | `pick_2cam` | Queued after Pi0.5 place. Same settings, 12 epochs ≈ 3,700 steps. |

Start a run (the request that launched `06501901`):

```bash
curl -s -X POST localhost:7860/api/jobs:train -H 'Content-Type: application/json' -d '{
 "training_target":"remote","remote_trainer_id":"2f3b705f-0228-413c-8957-fb117495574a",
 "project_id":"a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b","dataset_id":"4c2c41ae-a943-48ab-bd6c-6312dd48e595",
 "policy":"smolvla","model_name":"smolvla_place_2cam_v1","max_epochs":50,"batch_size":32,"val_split":0.1,
 "precision":"bf16-mixed","export_backends":["torch","openvino"],"backend_options":{"type":"modal","gpu":"H100"}}'
```

- Status: `GET /api/jobs/{id}`. Live log with `step=N/total`: `curl -sN localhost:7860/api/logs/job-{id}/stream`.
- Pause without losing progress: `POST /api/jobs/{id}:interrupt?keep_checkpoints=true`. It publishes the checkpoint as a model, exports it and downloads it (the download takes a few minutes and is not stuck). Resume with `base_model_id` (same camera layout only).
- **Studio runs one Modal training at a time.** A second job waits as `pending` until the first one ends.

## Next

1. When `smolvla_place_2cam_v1` finishes: check the eval loss, then run it on the arm from the place start pose (after the inspect sweep), with each plate task.
2. Pi0.5 place + pick are queued (see above). ACT on `pick_2cam` is still an option for a fast, small pick model. Pi0.5 speed on Modal is not measured yet: check steps/s when it starts and update the ETA.
3. Before running on the arm, run `src/vla/lock_cameras.sh`. Start from the `start` pose in `src/vla/poses.json` (the same as in recording).
4. Check that Studio's runtime accepts a 2-camera model in the 3-camera environment. It should match cameras by name, but this is untested.

## Update ~17:55

- `smolvla_place_2cam_v1` **done** (model `cee317ce`, torch + openvino), val loss ~0.07.
- `pi05_place_2cam_v1` running at 0.47 steps/s (8x slower than SmolVLA), ETA ~19:10.
- **Studio runs 2 Modal jobs at once** on the same trainer (correction to the note above). Started `smolvla_pick_2cam_v1` (job `a0b7e6b8-bb53-4702-93d3-d721f2082023`): `pick_2cam`, H100, batch 32, 30 epochs ≈ 9,200 steps, torch + openvino.
- `pi05_pick_2cam_v1` still queued; it starts when one of the two running jobs ends (~2.2 h at Pi0.5 speed).
- ~17:57: H100 pick run canceled at once (Peter: "best GPU"); restarted as `smolvla_pick_2cam_v1` on **H200**, job `f0438a5d-53ab-400c-99b3-e73755b0bbf3`, 9,270 steps, 2.9 steps/s, ETA ~18:50. No faster than the H100 (3.7 steps/s on place): SmolVLA is limited by data loading, not the GPU.
- SmolVLA place model files are local: `~/.local/share/physicalai/models/cee317ce-d36e-421a-84d5-c0b5e4ab2abb/exports/{openvino,torch}`.

## Update ~20:45: Pi0.5

- `pi05_place_2cam_v1` trained fully (3,720 steps) but Studio failed to download it (`docs/STUDIO_BUGS.md` #4: 42.7 GB archive vs 31 GB `/tmp` tmpfs). Not in Studio's model list.
- Fetched from the Modal volume to **`~/vla-models/pi05_place_2cam_v1/`**: `exports/openvino/` (pi05.xml/.bin 6.1 GB + tokenizer + manifest), `exports/torch/` (8.8 GB), `metrics.csv`, `artifact.zip` (full archive incl. model.ckpt).
- Val loss 0.051 after epoch 0, then flat at ~0.044 from epoch 1 to 19: more epochs didn't help.
- `smolvla_pick_2cam_v1` done (H200): Studio model `8a4d0568`.
- `pi05_pick_2cam_v1` (job `3fb946d1…`) training at ~0.42 steps/s, ETA ~22:15 + export; its download will hit the same bug. Fetch it with `modal volume get physicalai-training-92f4724e0e4b4e23aa0ef567321b515b jobs/3fb946d1-872f-4d8e-b652-262e6a663c37/artifact.zip ~/vla-models/pi05_pick_2cam_v1/` (~12 min).
