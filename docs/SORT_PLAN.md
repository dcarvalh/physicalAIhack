# Brick sort plan: control loop and priorities

Peter's plan, 5 Dec 2026. Visual version of the control loop: https://claude.ai/artifact/GVbPWcU5j714uFYsrHCtbQ (private to Peter until he shares it).

## Status (5 Dec, ~11:30)

Nothing runs end to end yet. The policies are the main blocker. Re-recording in progress: see `docs/PICK_RECORDING_HANDOFF.md`.

| Part | Status |
|---|---|
| VLA policies | **Trained, but barely work.** SmolVLA 5k, Pi0.5 1.5k and ACT 5k steps, all on `present_v1` only (25 noisy episodes). They perform very badly on the real arm. Ricotta Pi (Junction 2026, 2nd place) used 316 demos. |
| PLACE policy | No green-plate or blue-plate episodes trained yet. |
| PatchCore | `src/vision` code is ready; inspection photos not taken, no model. |
| State machine | Not written (`sort_cycle.py`). |
| OpenVINO | Policies still run as PyTorch on XPU via `src/vla/run_policy.py`, about 1–2 s per chunk, synchronous (arm pauses). |

## Decision: a thin state machine around the policy

Pure ML is not enough:

1. A VLA has no "subtask done" signal; it just keeps acting ([SeqVLA](https://arxiv.org/html/2509.14138v1)).
2. The good/bad verdict comes from PatchCore, outside the policy; something must turn it into the place instruction.
3. Short policy stages that start from in-distribution poses fail less ([SkipVLA](https://arxiv.org/pdf/2609.20648)).

Ricotta Pi used the same pattern ([repo](https://github.com/emiliodallatorre/hackjunction2026-intel), `sorting.py` and `run_model.py`). Their repo has no licence: rewrite, don't copy.

## The control loop

A slow supervisor (the state machine, ~10 Hz, CPU) steers a fast robot loop (`physicalai` `RobotRuntime`, 30 Hz ticks). It talks to the runtime through `PolicySource.set_task()` and `RobotRuntime.run(stop_event=...)`. One runtime and one loaded model for the whole session; only the task text changes.

| # | State | Who moves | Technology | Done when | If it fails |
|---|---|---|---|---|---|
| 1 | HOME | script (CPU) | physicalai robot driver; interpolated move, stop if a joint lags 30% of the move (collision) | at start pose | abort, hold pose |
| 2 | PRESENT | policy (iGPU) | `set_task("pick up a brick and present it to the camera")`, stop on presence watch | brick in inspection region 1–3 s and gripper closed | 30 s timeout → overhead brick check: no bricks → finish; bricks → home, retry once, then stop |
| 3 | FREEZE | script | send measured joint positions as target | arm still | – |
| 4 | ROTATE + INSPECT | script + PatchCore (NPU) | wrist roll through N angles, PatchCore per view, verdict = highest score | GOOD or DEFECTIVE | EMPTY → back to PRESENT once; unsure → one more view, then blue plate |
| 5 | UNROTATE | script | wrist roll back to its angle at FREEZE | pose matches place-demo start | – |
| 6 | PLACE | policy (iGPU) | `"place the brick on the green plate"` / `"place the brick on the blue plate"`, gripper release watch | gripper closed then open ≥0.5 s; inspection region empty | 15–20 s timeout: stop and flag |
| 7 | RETURN | script | same move as HOME; one JSONL line per brick | at home | – |

- "stop" in any state: SIGKILL, no cleanup motion. Every state has a timeout.
- Task texts must match the training data word for word.
- There is no separate CHECK state: the brick check is folded into PRESENT's timeout path: it only tells "table empty" from "policy missed". Count only inside the tape rectangle; the plates hold sorted bricks of the same colours.
- Record PLACE demos starting from the pose where UNROTATE leaves the arm.

### Devices

- **iGPU:** the policy, OpenVINO export, loaded once, async execution so the arm doesn't pause between chunks.
- **NPU:** PatchCore (+ YOLO11n if used) and the empty-region check.
- **CPU:** supervisor, robot ticks, camera capture/decode, scripted moves, safety clamp (`on_action_ready` callback), metrics.
- **Shared camera:** the inspection D415 (serial 243722061698) is both the policy's side camera and the inspector's input. One process owns the cameras and fans frames out to both.

### Where the models come from

Studio record → `src/vla/prepare_dataset.py` → **Modal** training → OpenVINO export → `RobotRuntime` on the laptop.

- Final model: Studio → Settings → Training Targets → Modal Provider. Its export is OpenVINO and plugs into `RobotRuntime`. Pi0.5 needs `PHYSICALAI_MODAL_GPU` ≥40 GB and gated HF weights.
- Quick experiments: our `src/vla/modal_train.py` (gives PyTorch checkpoints; ask a mentor if `physicalai` can export them).
- PatchCore: train on the laptop iGPU (no Modal), export for the NPU.
- Modal credit: $100 per person, jobs bill until stopped, 24 h max per job.

## Priorities

1. **Find out why the policies fail (~30 min, before recording).** Replay each model on its own training episodes (`run_policy.py --replay`). If predictions don't track the recorded actions, it's a pipeline bug: check `use_degrees=False`, camera-to-slot mapping, live resize = training resize, start pose. If replay is fine, the data is the problem. **Done ~12:00:** no pipeline bug (ACT presented a brick on the arm). The data is small *and* inconsistent: no fixed start pose, two different present poses, last 5 episodes with wrist roll −60..−74, see the work record.
2. **Record much more, cleaner data.** PRESENT 25 → 100–150 episodes (same start pose, varied brick positions, decisive motions). PLACE about 40–50 per plate, starting from the UNROTATE pose.
3. **Train on Modal through Studio → OpenVINO → iGPU.** Prove the chain with a cheap SmolVLA/ACT run first. Consider one ACT model per stage (present, place-green, place-blue): the state machine picks the model, no language needed; ACT learns well from small data and takes ~3 ms per chunk on the iGPU (Ricotta Pi).
4. **PatchCore, in parallel** (another person): ~200 good, ~100 marked, ~20 empty photos → train → NPU. See `src/vision/README.md`.
5. **`sort_cycle.py`, in parallel:** HOME → PRESENT → FREEZE → INSPECT → PLACE → RETURN with timeouts and stop. Testable with a dry run and the weak models.
6. **Metrics for the efficiency score:** per brick, latency per inference step, cycle time, power, temperature (`~/openvino-tools/telemetry.py`, `bench.py`).
7. **After 1–6 work:** rotate + re-inspect, re-grasp on EMPTY, async/RTC execution, INT8, brick check on the timeout path.

**Risk:** if the policies stay bad and recording falls behind, there's no fallback demo. The classic scripted sorter is parked on `peter/hue-colour-mask`; Peter's call.

Judging: 25% each for task success, Intel integration (NPU/iGPU, OpenVINO, Robotics AI Suite), efficiency (latency, thermals, power), creativity and presentation.
