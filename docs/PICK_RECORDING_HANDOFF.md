# Handoff: pick recording + inspection pose (5 Dec 2026, ~12:15)

State of the work Peter and Claude did on Peter's laptop, written so another account or session can continue.
Branch: `worktree-sort-data-diagnosis` (not merged into `main` yet). Plan and control loop: `docs/SORT_PLAN.md`.

## Why we are re-recording

`present_v1` (25 Studio episodes) made policies that barely work. No pipeline bug was found (ACT once presented a
brick on the real arm). The data is small **and** inconsistent: no fixed start pose, two different "present"
end poses, episodes 20-24 with wrist roll -60..-74 while 0-19 are near 0, and the present pose put the brick
~8 cm from the inspection camera (blurred, clipped). Details: record of work, entry "~12:00".

## Decisions (Peter)

1. **The policy only learns "pick up a brick"**: episodes end with the brick lifted ~5 cm and held still.
   Moving it to the camera is **scripted**: a joint glide to the fixed inspection pose in `src/vla/poses.json`.
2. **Inspection crop = plain wall only**: square x=420, y=30, size 440 in the 1280x720 inspection D415
   (serial 243722061698). Background inside it is wall only (no laptop, window, door or plates).
3. **Inspection pose** (found with the probe, `docs/inspect_pose/sweep_02.jpg`): pan -22.4, lift -39.3,
   elbow 38.9, wrist flex 43.5, roll -53.8, gripper 18.4. Brick ~16 cm from the lens, 190-230 px, stays inside
   the crop while roll sweeps -98..-4 (about 160 deg: underside, then the stud sides).
   **To do:** Peter wants it "a tiny bit closer". Redo with the probe (2 min).
4. **Home / start pose = the leader's folded rest pose** (pan -2.8, lift -98.9, elbow 99.7, wrist flex -57.9,
   roll -53, gripper 29.2). It is stable under gravity, so the leader doesn't drop when its torque is released
   after a reset. (The first version used a raised pose and the leader fell when released.)
5. **Recordings must end up in Physical AI Studio.** We record with our own loop (it needs the scripted reset),
   stored exactly like Studio's own datasets (1280x720, Studio camera names), and import the finished dataset
   into Studio (Import dataset; API: `POST /api/projects/{id}/imports/datasets:prepare` → `:upload` →
   `:finalize`). Studio project `EWBN #3` = `a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b`.
6. Peter wants slow, one-step-at-a-time instructions while he teleoperates.

## Tools (all in `src/vla/`, run with Studio's Python)

```bash
cd ~/physicalAIhack          # or this worktree
PY=~/physical-ai-studio/application/backend/.venv/bin/python
# Needed for the OpenCV windows (this OpenCV only ships the X11 plugin; Qt can't find it by itself):
export DISPLAY=:0 QT_QPA_PLATFORM=xcb XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1) \
  QT_QPA_PLATFORM_PLUGIN_PATH=~/physical-ai-studio/application/backend/.venv/lib/python3.13/site-packages/cv2/qt/plugins/platforms
```

| Tool | What it does |
|---|---|
| `$PY src/vla/record_pick.py` | Recording loop → `~/vla-recordings/pick` (LeRobot v3, 1280x720, task "pick up a brick"). |
| `$PY src/vla/inspect_pose.py --out runs/inspect_pose/<name>` | Teleop probe for the inspection pose: live crop view, auto snapshots, `s` = wrist-roll sweep, `q` = quit. |
| `src/vla/poses.json` | `home`, `inspect`, `inspect_roll_sweep`, crop box. Read by `record_pick.py`. |

### One episode in `record_pick.py`

1. RESET: both arms glide to `home` (3 s), the leader goes limp. Hands off the leader until GO.
2. GO (recording): pick a brick, lift ~5 cm, hold still. **The episode ends and is kept by itself**
   (`PickJudge`: the gripper stops in the holding range 14-26, where an empty gripper closes to 8-13; then the
   arm moves >6 units; then everything is still for 1 s). The top line of the window says what it waits for;
   "EMPTY GRIP?" means it closed on nothing. `d` = discard, space = keep by hand, `q` = quit.
   After 45 s it stops and waits for space/d.
3. NOT RECORDING: teleop stays on. Put the brick back somewhere new, open the gripper, press space → next reset.

Stop it cleanly with `q` in the window, or Ctrl+C / `kill -INT <python pid>` (not the wrapper shell). Then
`finalize()` runs. A dataset left with 0 episodes is removed on the next start.

### Recording protocol (to fix what was wrong in present_v1)

- Same start pose every time (the script does it). Vary only which brick and where it is.
- One decisive pass, ~10 s. Open, go down, close, lift straight up, hold.
- Target: ~100 episodes, then train (ACT first: learns from small data, ~3 ms/step on the iGPU).
- Keep 2-3 episodes aside for replay on unseen data.

## Data now

| Where | What |
|---|---|
| `~/vla-recordings/pick` | New dataset, **0 episodes** (recording stopped before the first one). |
| `~/vla-recordings/pick_v1` | Test run at 640x360: ep 0 = good pick, ep 1 = idle (Peter: discard). Not for Studio. |
| `~/vla-data/present_v1` | Old prepared present data (25 eps). |
| `runs/inspect_pose/probe1/` (gitignored) | Probe snapshots + sweeps; the chosen ones are copied to `docs/inspect_pose/`. |

## Next steps

1. Probe again, inspection pose a tiny bit closer → update `inspect` in `poses.json`.
2. Record ~100 pick episodes with `record_pick.py`.
3. Import `~/vla-recordings/pick` into Studio (project EWBN #3).
4. `prepare_dataset.py --src ~/vla-recordings/pick --name pick_v2` → train ACT on Modal (`modal_train.py`) and/or
   through Studio's Modal target.
5. Write the scripted part: lifted pose → glide to `inspect` → roll sweep with PatchCore → glide to plate
   (`sort_cycle.py`, see SORT_PLAN).

## Gotchas seen today

- Leader found with torque ON at ~11:30 (cause unknown; maybe a power cycle). LeRobot's leader connect turns it off.
  Manual fix: disable torque on the leader bus (serial 5C93149332) only when it rests folded.
- One-off `Failed to enable torque ... wrist_flex (ID 4): Operation timed out` on follower connect: all servos were
  fine when pinged (7.7 V, 30 C); just rerun.
- After replugging, ttyACM numbers swap; every script finds the arms by USB serial (follower 5B8E115559,
  leader 5C93149332).
- `git push` to `main` was blocked by the permission classifier this session; work is on the branch.
