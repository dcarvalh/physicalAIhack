# Place model on the arm: how it was run, and the next step (control loop)

David's laptop, 5 Dec 2026, ~18:15. **Read this first in a new session** that touches running models on the SO-101.
Related: `docs/STUDIO_TRAINING_HANDOFF.md` (training), `docs/STUDIO_BUGS.md` #1 (wrong-arm bug), `DAVID_INTEL_CLAUDE_RECORD_OF_WORK.md`.

## Status

- **Place = SmolVLA `smolvla_place_2cam_v1`**, Studio model `cee317ce-d36e-421a-84d5-c0b5e4ab2abb`, at
  `~/.local/share/physicalai/models/cee317ce-…/exports/openvino` (also torch). One model, both plates; the task text picks the plate.
  Val loss 0.23, val action error 4.7 (gripper 10.4 = worst joint).
- Inputs: state (6, normalized units), `images.overhead camera ` (trailing space!) and `images.end effector cam` (trained 640x360; the runtime gives raw 1280x720 frames and the export resizes), task string. Output: 50x6 action chunk. ~62 ms per chunk on the iGPU (OpenVINO `GPU`), 8-9 s compile at load.
- Offline: task text steers the plate (same frame: green → chunk-end pan ~50, blue → ~27; demos 49.7 / 22-27). `src/vla/check_studio_export.py`.
- On the arm (runs 5 and 6, 15 s each): green ended at pan 48.5, gripper open; blue ended at pan 27.6, gripper open. Peter watched the drops.
- **Pick = SmolVLA `smolvla_pick_2cam_v1`**, Studio model `8a4d0568-99a6-4d08-97e7-2f7dbe269040` (trained on `pick_2cam`, 53 eps, H200, 30 epochs; downloaded 18:38). Val action error 2.94, val loss 0.19. Task text: exactly `pick up a brick`.
  **First arm run 19:05: grasped and lifted a brick** (10 s, guard passed; ended gripper 18.2, pan -30.7, lift -21.3). Run it:
  `$PY -I src/vla/settle_place_start.py pick` (pick start = median first state of the demos `[-5.4,-31.2,11.9,81.7,-53.9,29.0]`, gripper open) then
  `cd src/vla && MODEL=8a4d0568-99a6-4d08-97e7-2f7dbe269040 $PY -I studio_run_model.py "pick up a brick" 10`, then `touch STOP`.
  Closing the session keeps follower torque on (physicalai SO101 `disconnect` holds position), so a lifted brick does not drop. Don't run the pick settle with a brick held: it opens the gripper to 29.
- Inspection (PatchCore) works offline: `src/vision`.

## How the place was run (the procedure that works)

All with Studio's venv: `PY=~/physical-ai-studio/application/backend/.venv/bin/python`. Studio backend must be up (:7860).
Arms are always addressed by **USB serial**: follower `5B8E115559`, leader `5C93149332`. The ttyACM numbers swap on replug.

1. Free the arm: close any Studio teleop/run session (UI tab or script). Check `fuser /dev/ttyACM0 /dev/ttyACM1` is empty.
2. Cameras: `~/lock_cameras.sh` (lost on replug/reboot).
3. Start pose = median first state of the place demos `[-23.6, -8.3, -3.7, 66.1, -53.0, 17.2]` (= the `inspect` pose with a brick held):
   ```bash
   $PY -I src/vla/settle_place_start.py      # glides there, exit 0 if all arm joints within 1.5
   ```
   It approaches shoulder_lift and elbow **from below**: from above they stop ~5 units short (gravity + servo deadband), and
   `move_to_start.py` alone left shoulder_lift at -2.8. If the gripper is open (>30) it keeps it open (no brick); else holds 17.2.
4. Brick: `$PY -I src/vla/gripper.py 50` (open), the human puts the brick between the fingers and says go, `$PY -I src/vla/gripper.py 17.2` (closes; stops ~18.7 on a brick). Then run step 3 again to correct any creep.
5. Run the model through Studio's runtime websocket (holds the session; arm keeps torque until it closes):
   ```bash
   cd src/vla && $PY -I studio_run_model.py "place the brick on the green plate" 15     # or "... blue plate"
   touch src/vla/STOP     # ends the session (also stops the model early)
   ```
   Model ids in the script: project `a8d6bf43…`, environment "Brick sorting station" `f04e7e6c…`, model `cee317ce…`, backend `openvino`, device `GPU`, control `{"type":"model","task":…,"hz":30}`.
   Exact task texts only (as recorded): `place the brick on the green plate` / `place the brick on the blue plate`.
6. Afterwards: `touch STOP`, then `settle_place_start.py` again to return.

### The wrong-arm guard (never skip)

On 5 Dec 18:03 the first Studio run drove the **leader**: the backend caches serial→ttyACM at start and the arms had swapped on a 14:31 replug (`docs/STUDIO_BUGS.md` #1). `studio_run_model.py` now refuses to act unless:
- `GET /api/robots/catalog/SO101_Follower/discover` (forces a rescan, no backend restart needed) agrees with `/dev/serial/by-id`, and
- after `load_environment`: the backend **main** process holds only the leader port (its app.log line "SO-101 connected … 5C93… role=leader"), and a **separate** owner process holds the follower port. The follower's owner process does not log to app.log, so don't look for a follower line there.
If a check fails it unloads the environment before any `set_control`.

### Gotchas met while setting this up (each cost time)

- Our `run_policy.py` loads LeRobot checkpoints, not Studio exports; Studio exports run with `physicalai.inference.InferenceModel(export_dir, backend="openvino", device="GPU")` and `predict_action_chunk({"state": (1,6) f32, "images.<cam>": (1,H,W,3) uint8, "task": [str]})`.
- Studio's runtime reads only the cameras the model's manifest names (`runtime_session/model.py:model_inputs`), so a 2-cam model runs in the 3-cam environment.
- A runtime session lives exactly as long as its websocket; commands: `load_environment` (environment draft = the object from `GET /api/projects/{p}/environments`), `load_model`, `set_control`, `set_control null` = stop, `unload_environment`.
- `uv run … physicalai-studio serve` is a wrapper; the backend main process is the `.venv/bin/python … physicalai-studio serve` child.
- Shell: `git` and `gh` exist only in conda env `lerobot312` (`~/miniforge3/envs/lerobot312/bin/git`).

## Next: one control loop (pick → inspect → place)

Draft for the next session; nothing below is built yet.

```
home ─▶ PICK (model, "pick up a brick") ─▶ glide to INSPECT + 12-view roll sweep (script, side D415)
     ─▶ PatchCore verdict (good / defect) ─▶ settle to place start (brick held)
     ─▶ PLACE (SmolVLA, task = green if good else blue) ─▶ glide home ─▶ repeat
```

**Decided (Peter, 5 Dec ~18:25): one program controls the arm, the cameras and everything else.** Explainer page: https://claude.ai/artifact/EwiEoJZmpY2aDD7ZwajE3E (source `docs/control-loop-plan.html`).

**Update 18:35: Mike already built the loop: `src/vla/sort_cycle.py`** (option B: own 30 Hz loop, LeRobot follower by serial, both models as `InferenceModel`, side D415 via librealsense, dashboard events; `--hand-pick` runs it without a pick model). Dry-run passes here; not yet run on the arm. Use and fix it rather than rebuilding on `RobotRuntime`. Crop box fixed 19:15: `poses.json` now `[470,75,440,440]`, the box PatchCore was trained on (reproduces the training crops exactly). Difference vs the place runs that worked: both Studio's sync mode and sort_cycle predict 50 actions, play 25, then predict again with a ~62 ms pause; only Studio blends into the new chunk over 5 ticks (LerpSmoother), sort_cycle switches at once. **Run it with `src/vla/sort_master.py`** (checks first, dry run by default, `--real` + typed "go" to move; see CLAUDE.md "Sort cycle").

**Refined plan (superseded by sort_cycle.py, kept for reference):** don't write our own loop. Use the loop Studio itself runs, `physicalai.runtime.RobotRuntime` (Studio venv, physicalai 0.4.1). It reads the arm and cameras each tick, asks an *action source* (`update(robot_state, camera_frames, step) -> action`, plus `connect`/`disconnect`) for the action, and sends it. It has `run(duration_s, stop_event)`, `stop()`, interpolation, and callbacks (rerun, jsonl). Give it **one action source of our own, `SortCycle`**: a state machine whose phases are pick (`PolicySource` + `InferenceModel`), glide, inspect sweep + PatchCore, settle, place (`PolicySource`, `set_task` from the verdict), home. Both models stay loaded. Gotcha: `PolicySource._to_model_input` passes **every** camera frame to the model, so `SortCycle` must give each policy only its own cameras (place: overhead + wrist). Why not the Studio app: one model per session (a swap reloads, ~9 s), control types are only teleop/model/autopilot (no move-to-pose), no inspection support, a model run never ends by itself, and the port cache bug.

Earlier comparison, kept for reference:
- A) Orchestrate Studio sessions for the model phases and LeRobot for the scripted phases: every handover closes/opens the port, re-loads the model (8-9 s compile each time), and re-runs the wrong-arm check. Slow and fragile.
- B) Our loop opens the follower once (LeRobot `SOFollower`, `use_degrees=False`, `disable_torque_on_disconnect=False`, port by serial), opens the cameras once (by USB serial + format, V4L2 backend; see `src/vla/run_policy.py`), keeps **both** models loaded via `InferenceModel` (pick + place; ~62 ms/chunk place on the iGPU), and runs the scripted inspect from `record_pick.py` (`Script.glide`, `inspect()`) in the same process. No Studio at run time, so no stale-port bug. Must copy Studio's execution: 30 Hz, chunk of 50, request a new chunk when the queue runs low (Studio `ExecutionConfig` sync / request_threshold).
- The side D415 belongs to PatchCore (`src/vision/inspector.py` `Inspector`); the models only use overhead + wrist.

**Phase ends** (the arm runs were a fixed 15 s; demos are ~4.4 s for place):
- Pick done: reuse `PickJudge` (record_pick.py): gripper in the holding range (14-26) and lifted ≥ 6, still for 1 s. Timeout → retry/home.
- Place done: reuse `PlaceJudge`: moved ≥ 10 from start, gripper open ≥ 27, still 1 s. Then glide home.
- Inspect: empty-crop check already in `inspect()` (no brick in the crop → dropped → back to pick).

**Open points**
- Inspector decision: per-view threshold 0.96 is hand-set; the 12-view mean needs its own threshold (see record of work 16:45-18:00).
- The place start must be the exact demo pose: after the sweep, go through the from-below approach (`settle_place_start.py` logic) with the brick held.
- Pick start pose: whatever the pick demos used (`poses.json` `start`/home); check against the pick dataset's median first state like for place.
- Safety: a STOP file / key that kills motion immediately (Peter: "stop" = SIGKILL, no cleanup motion); start and end in the folded home pose.
