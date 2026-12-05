# RESUME HERE: brick-sort pick recording (state at 5 Dec 2026, ~12:20)

Read this one file to continue where Peter and Claude stopped. Copies: `~/RESUME_PICK_RECORDING.md` (home folder)
and `docs/PICK_RECORDING_HANDOFF.md` on git branch `worktree-sort-data-diagnosis` (repo `~/physicalAIhack`,
remote dcarvalh/physicalAIhack; not merged into `main`). Wider plan: `docs/SORT_PLAN.md` on the same branch.

**To a new Claude session:** read this file, then do "First actions" below. Work with Peter as described in
"How Peter wants to work".

---

## 1. Where we are, in one paragraph

The brick sorter needs a policy that picks bricks. The first policies (ACT/SmolVLA/Pi0.5 trained on Studio dataset
`present`, 25 episodes) barely work because the demos were few and inconsistent. We decided to re-record a simpler
task, **"pick up a brick"**, with a script that puts both arms in the same start pose before every episode and
judges each episode by itself. The recorder (`src/vla/record_pick.py`) and the inspection pose are ready. We stopped
**before recording the first real episode**: `~/vla-recordings/pick` has 0 episodes.

## 2. Decisions so far (Peter)

1. **Policy = pick only.** An episode ends with the brick lifted ~5 cm and held still. Moving the brick to the
   inspection camera is **scripted** (joint glide to the fixed `inspect` pose), then a scripted wrist-roll sweep
   with PatchCore, then (later) place on a plate. The state machine around it is in `docs/SORT_PLAN.md`.
2. **Start/home pose = the leader's folded rest pose**: pan -2.8, lift -98.9, elbow 99.7, wrist flex -57.9,
   roll -53, gripper 29.2. It's stable under gravity. (A raised home made the leader fall when its torque was
   released. Peter: "that cannot be".)
3. **Inspection crop = plain wall only**: square x=420, y=30, size 440 px in the 1280x720 image of the inspection
   D415 (serial 243722061698). Peter's idea: the brick only appears against the blank wall.
4. **Inspection pose** (joint values in `src/vla/poses.json` → `inspect`): pan -22.4, lift -39.3, elbow 38.9,
   wrist flex 43.5, roll -53.8, gripper 18.4. Brick ~16 cm from the lens, 190-230 px wide, stays in the crop while
   roll sweeps -98..-4 (underside, then stud sides). Evidence: `docs/inspect_pose/sweep_02.jpg`.
   **Peter wants it "a tiny bit closer"** → redo with the probe before relying on it.
5. **Recordings must end up in Physical AI Studio.** Our recorder stores them exactly like Studio does (LeRobot v3,
   1280x720, Studio camera names "overhead camera " / "end effector cam" / "table side camera"), then the finished
   dataset is imported into Studio project **EWBN #3** (`a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b`) via Studio's
   Import dataset (API: `POST /api/projects/{id}/imports/datasets:prepare` → `PUT .../{job}:upload` →
   `POST .../{job}:finalize`; Studio runs at http://localhost:7860). Not done yet.
6. Episodes are judged automatically (Peter asked for it): see section 5.

## 3. How Peter wants to work

- Peter teleoperates with the leader arm; Claude runs the scripts in the background, watches the log, and coaches.
- **One step at a time, short messages.** Peter said "you're talking too fast. Slow down and tell me what to do."
  Number the step, say exactly what to do, then wait.
- Claude may treat a step as done when the camera/log shows it is done (Peter: "assume done when you see it's okay").
- Comment on each event briefly; don't flood.
- Standing rule: after each significant step, append a dated entry to `PETER_INTEL_CLAUDE_RECORD_OF_WORK.md`.

## 4. Hardware and environment

- Laptop user `intel`. Follower arm USB serial **5B8E115559**, leader **5C93149332** (ttyACM numbers swap after a
  replug; all scripts find arms by serial). Calibrations: LeRobot ids `follower` / `leader` (never recalibrate).
- Cameras: overhead D415 (USB serial 344223022170, opened as V4L2), wrist `USB2.0_CAM1` (MJPG), inspection/side
  D415 RealSense serial 243722061698. All 1280x720@30.
- Python: `PY=~/physical-ai-studio/application/backend/.venv/bin/python` (LeRobot 0.7, Studio's venv).
- OpenCV windows need (this OpenCV ships only the X11 plugin and Qt can't find it alone):
  ```bash
  export DISPLAY=:0 QT_QPA_PLATFORM=xcb XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1) \
    QT_QPA_PLATFORM_PLUGIN_PATH=~/physical-ai-studio/application/backend/.venv/lib/python3.13/site-packages/cv2/qt/plugins/platforms
  ```
- Close any Studio teleop/recording session before running our scripts (they need the arm ports and cameras).
- **State at handoff:** both arms folded at the rest pose; follower torque on (holding); leader torque off;
  no script running.

## 5. Tools (in `src/vla/` on the branch)

### `record_pick.py`: the recording loop
Run (from the repo root, with the env above): `$PY -u src/vla/record_pick.py` → `~/vla-recordings/pick`
(resumes if it exists; a leftover with 0 episodes is deleted and restarted). Window: 3 cameras stacked vertically
(overhead, wrist, side), status line on top. Each episode:

1. **RESET** (hands off the leader): leader and follower glide together to `home` (3 s), then the leader goes limp.
   Log: `reset done ...`, `GO: episode N`.
2. **GO, recording**: pick a brick, lift ~5 cm, hold still. **Ends and is kept by itself** when `PickJudge` sees:
   gripper settled in 14-26 (holding a Duplo 2x2 ≈ 17; an empty close goes to 8-13) → the arm then moves
   > 6 units → everything still for 1 s. Log: `auto: GOOD ...`, `kept episode N`. Status shows "EMPTY GRIP?"
   if it closed on nothing. Keys: `d` discard, space keep by hand, `q` quit. At 45 s it stops and waits for space/d.
3. **NOT RECORDING**: teleop on. Put the brick back somewhere new, open the gripper, press space → next RESET.

Stop: `q` in the window, or `kill -INT <python pid>` (the Python process, not the wrapper shell). That runs
`finalize()`. Judge checked offline on test data only (good pick auto-ended at 20.4 s; idle episode never ended).
**Not yet run on the arms with the rest-pose home + 1280x720 storage.** Watch the first episode closely.

### `inspect_pose.py`: find/adjust the inspection pose
`$PY src/vla/inspect_pose.py --out runs/inspect_pose/<name>`. Follower eases onto the leader (3 s), then copies it.
Window = inspection camera with the white crop square; brick box green when inside; shows size px, distance,
offset from crop centre, sharpness. Auto snapshot after 1.5 s still (`runs/.../poses.jsonl`, images incl.
256 px crop). Keys: space snapshot, `s` roll sweep (8 views, saves `sweep_NN.jpg`), `q` quit.
Tips from the first session: keep wrist roll away from its ends (±98) so the sweep can turn both ways; the
gripper should point across the camera view, not into it.

### Other files
- `src/vla/poses.json`: `home`, `inspect`, `inspect_roll_sweep` [-98, -4], crop box.
- `src/vla/prepare_dataset.py --src ~/vla-recordings/pick --name pick_v2`: makes the training set (640x360, trims
  idle start, caps end hold). `src/vla/modal_train.py`: trains on Modal. `src/vla/run_policy.py`: runs a policy.
- `src/vla/move_to_start.py`: old start-pose mover (uses the old raised pose; not used by the recorder).

## 6. Data

| Where | What |
|---|---|
| `~/vla-recordings/pick` | The new dataset. **0 episodes.** |
| `~/vla-recordings/pick_v1` | Test only, 640x360: ep 0 good pick, ep 1 idle (Peter: discard). Don't import. |
| `~/vla-data/present_v1` | Old prepared `present` data (25 eps). |
| `~/vla-runs/` | Old trained models (ACT/SmolVLA/Pi0.5 on present_v1, all weak). |
| `runs/inspect_pose/probe1/` (gitignored, in the worktree) | Probe snapshots + sweeps. |

## 7. First actions for the next session

1. `cd ~/physicalAIhack && git fetch && git checkout worktree-sort-data-diagnosis` (or work in the existing
   worktree `~/physicalAIhack/.claude/worktrees/sort-data-diagnosis`).
2. Ask Peter if he wants the inspection pose closer **now** or after recording. If now: run `inspect_pose.py`,
   coach him one step at a time to bring the brick ~2-3 cm closer inside the crop, press `s`, check the sweep
   stays inside the crop, update `inspect` in `poses.json`.
3. Start `record_pick.py` in the background with the env from section 4. Watch the log for `GO`, `auto:`, `kept`,
   `discarded`, `EMPTY`, `Traceback`. Coach Peter: GO → pick, lift, hold → (auto keep) → put back, open, space.
4. After the first kept episode, check it: gripper trace and frame count in `~/vla-recordings/pick/data`, and that
   the frames are 1280x720.
5. Record ~100 episodes (vary brick and position, same start pose, one decisive ~10 s pass). Keep 2-3 aside.
6. Import into Studio (EWBN #3). Then `prepare_dataset.py` → train ACT (Modal) → test with `run_policy.py`.
7. Then the scripted part (`sort_cycle.py`): lifted → glide to `inspect` → roll sweep + PatchCore → place.
8. Merge the branch into main when Peter agrees (this session's push to main was blocked by the permission system):
   `git checkout main && git pull && git merge worktree-sort-data-diagnosis && git push`.

## 8. Background: why the first policies failed (diagnosis, ~12:00)

- Pipeline OK: replay on a training episode matched (ACT MAE 3.3, SmolVLA 2.0 normalized units) and ACT once picked
  and presented a brick on the real arm (`~/vla-rollouts/first_working.mp4`). SmolVLA/Pi0.5 hovered, never grasped.
- `present_v1` problems: start pose not fixed (std 16-28 units on lift/elbow/wrist/roll; ~8 episodes start above a
  brick); two different present end poses; eps 20-24 with roll -56..-74 vs ~0 for the rest; 7.5-27.8 s episodes;
  3-7 bricks in training scenes vs 1-2 in tests; the present pose put the brick ~8 cm from the inspection camera
  (blurred, clipped).

## 9. Gotchas seen

- Leader was found with torque ON (~11:30, cause unknown, maybe a power cycle); switched off by hand. LeRobot's
  leader connect turns it off anyway.
- One-off follower connect error `Failed to enable torque ... wrist_flex (ID 4): Operation timed out`: all servos
  pinged fine (7.7 V, ~31 C); rerun.
- `inspect_pose.py` sweep: if roll starts at its end stop, half the views are identical.
