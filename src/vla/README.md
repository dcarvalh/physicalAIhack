# src/vla: the sort loop, arm scripts and policy data

## The sort loop

| File | What |
|---|---|
| `../../sort` | launcher: picks models by name from `config/models/*.toml`, logs to `runs/sort/<time>_<pick>-<place>-<detector>/` |
| `sort_master.py` | pre-flight checks (Python, models, crop, arm by USB serial, cameras), then starts the loop, the dashboard and telemetry |
| `sort_cycle.py` | the loop: pick (policy) → inspect (4 wrist rolls, detector) → place (policy) → start pose; stop/e-stop handling |
| `poses.json` | the scripted poses (start, inspect, crop box `[470, 75, 440, 440]` in the side D415) |
| `lock_cameras.sh` | locks exposure and white balance at the start pose (run by the loop) |
| `pick_jitter.py` | arm jitter after each lift, from `runs/sort/<run>/ticks/` |

The loop runs in Studio's backend venv (`~/physical-ai-studio/application/backend/.venv`, OpenVINO 2026.5, the
physicalai `InferenceModel`), with both policies on the iGPU. The OpenVINO cache is `~/.cache/sort_ov` (load 18 → 2–3 s).
- **Async chunks.** `--async-chunks --async-lead 9`, the default: the next 50-action chunk is computed in a thread
  9 ticks before the current one runs out. A Pi0.5 chunk takes 180–250 ms and the arm waits 0 ms.
  `--sync` brings back the old blocking loop.
- **End on event.** `--end-on-event`, the default: pick ends 9 ticks after "lifted", place ends 9 ticks after
  "released".
- **Pick watchdog.** A pick times out after 30 s and is tried again. Every try is logged in `cycles.jsonl` with the
  judge's status, the gripper reading, `policy_ms` and `stall_ms`.

## How the models were made

1. Record with the leader arm: `record_pick.py`, which resets every episode to the same start pose and auto-judges it.
   Check the cameras first with `camera_check.py`.
2. Shrink the data for training: `downscale_dataset.py` (to 360p), then `drop_cameras.py` (keeps overhead + wrist;
   the side camera is for inspection only). Import with `studio_import.sh`.
3. Train in Physical AI Studio on Modal (Pi0.5 full fine-tune, H200, batch 32). Studio exports torch + OpenVINO.
   Pi0.5 artifacts (~45 GB) do not download through Studio, so fetch them with `modal volume get`
   (docs/studio-bugs.md #4) into `~/vla-models/<name>/`.
4. Make INT8 copies with NNCF INT8_SYM, weights only (`physicalai.export.hooks.compress_weights_openvino_int8_sym`,
   Studio's hook) into `~/int8_variants/`. They run on the iGPU only, because the CPU compile fails.
5. Check a model offline with `check_studio_export.py GPU`, which measures joint error against recorded demos.
   Then try it on the arm with `./sort --real --pick <name>`.

| Model | Data | Training | Offline joint error |
|---|---|---|---|
| pick `pi05_v3` (+ `_int8`, default) | `pick_2cam_v2`: 53 single-brick + 50 multi-brick demos | 8 epochs | FP16 0.99–1.04, INT8 0.98 |
| place `pi05_v1` (+ `_int8`, default) | `place_2cam`: 51 demos (26 green, 25 blue) | 20 epochs | INT8 within 5 % of FP16 |

The other names in `config/models/` (SmolVLA MVP, `pi05_v1/v2/v4` pick) stay selectable. IDs and Modal details are in
docs/how-we-worked/notes/STUDIO_TRAINING_HANDOFF.md. How a model was first run on the arm: docs/how-we-worked/notes/PLACE_RUN_HANDOFF.md.

## Older pipeline: LeRobot training outside Studio

The final models were not trained with this pipeline. It is kept for ACT, G0.5 and NAT VLA experiments.
`prepare_dataset.py` (Studio dataset → `~/vla-data/<name>`, 640x360, idle trimmed) → `modal_train.py` (lerobot-train
on Modal) → `run_policy.py` (SO-101 + cameras, torch XPU).

```bash
PY=~/physical-ai-studio/application/backend/.venv/bin/python; M="uvx --from modal>=1.6.3,<2 modal"
$PY src/vla/prepare_dataset.py --src present --name present_v1
$M run --detach src/vla/modal_train.py::main --policy smolvla --dataset present_v1   # also pi05, act, g05, nat_vla
$M run src/vla/modal_train.py::fetch --run-name <run>     # -> ~/vla-runs/<run>/checkpoints/<step>/pretrained_model
$PY src/vla/run_policy.py --model <dir> --replay ~/vla-data/present_v1 --episode 0      # offline
$PY src/vla/run_policy.py --model <dir> --dry-run --duration 10                         # no motion
```

- Camera slots: overhead → SmolVLA `camera1` / Pi0.5 `base_0_rgb` / G0.5 `exterior`; wrist → `camera2` /
  `left_wrist_0_rgb` / `wrist_right`.
- G0.5 (`lerobot/g05_so101`, non-commercial licence) and NAT VLA (`ahad-j/nat-vla-450m`) each need their own
  venv with the LeRobot build that was used for training (`lerobot[...,g05]==0.7.0`, or the NAT revision in `common.py`).
- Follower `use_degrees=False`, because Studio records normalized units. Pi0.5 in PyTorch on XPU took ~1.5 s per
  chunk; that is why the loop uses OpenVINO exports.

For closed-loop evaluation of a pick checkpoint on seeded Isaac Sim scenes, use the [simulation evaluator](../data-collect/README.md#evaluate-a-pick-checkpoint-in-simulation).

A checkpoint trained with station-calibrated simulation data must include a
top-level `sim_joint_map` object in `vla_meta.json`. Set `format_version` to
`1`. Set `joints` to the six action feature names in order, including their
`.pos` suffixes. Set `scale` and `offset` to the six values from the training
dataset. The simulator adapter converts each state with
`policy = scale * sim + offset`. After the checkpoint action processor runs,
the adapter converts the absolute targets with `sim = (policy - offset) / scale`.
Both conversions limit the five arm joints to −100 through 100 and the gripper
to 0 through 100. At a limit, the inverse can lose information. Older checkpoints
without this object use a scale of one and an offset of zero.
