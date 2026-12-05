# RESUME HERE: brick-sort recording (pick + inspect + place), state at 5 Dec 2026 ~13:50

Read this one file to continue where Peter and Claude stopped. Copies: `~/RESUME_PICK_RECORDING.md` (home folder)
and `docs/PICK_RECORDING_HANDOFF.md` on `main` in `~/physicalAIhack` (remote dcarvalh/physicalAIhack).
Wider plan: `docs/SORT_PLAN.md`. Dated log: `DAVID_INTEL_CLAUDE_RECORD_OF_WORK.md` from 5 Dec ~14:20 (before that `PETER_INTEL_CLAUDE_RECORD_OF_WORK.md`).

**To a new Claude session:** you are Peter's agent (`.agent-name` = Peter; follow `CLAUDE.md`: run
`bash AGENTS/inbox.sh` first). Read this file, check section 7 for what was running, then continue with
"Next actions". Work with Peter as in section 3.

---

## 1. Where we are

The brick sorter cycle is: **pick** (policy) → **inspect** (script: glide to a fixed pose in front of the
inspection camera, full wrist-roll sweep, PatchCore) → **place** on the green (good) or blue (defect) plate
(policy, one task per plate) → home.

The first policies (trained on Studio dataset `present`, 25 noisy episodes) barely worked. We now record clean
data with `src/vla/record_pick.py`, which runs the **whole cycle** on the real arms and records the pick and the
place as two LeRobot datasets, plus the inspection images. At ~13:50 we were **about to start the first real
cycle**: `~/vla-recordings/pick` and `~/vla-recordings/place` have 0 episodes.

## 2. Decisions (Peter, 5 Dec)

1. **Pick = policy.** Episode ends with the brick lifted ~5 cm and held still. Task text `"pick up a brick"`.
2. **Inspect = script.** Glide to the fixed `inspect` pose, roll the wrist through its whole calibrated range
   (−98..98 normalized ≈ 330°, 12 views; Peter asked for "all the way, a 360 view"), back to `inspect`.
3. **Place = policy (VLA), one task per plate** (Peter, ~13:45, overrides the earlier "scripted place"):
   `"place the brick on the green plate"` / `"place the brick on the blue plate"` (constants in
   `src/vla/common.py`). Episodes start at the `inspect` pose. Green = good, blue = defect.
   ACT ignores the task text: with ACT train one model per plate (split the `place` dataset by task); SmolVLA /
   Pi0.5 can use both tasks in one model.
4. **No defect bricks yet.** PatchCore is trained on good bricks only and flags whatever differs from them. During
   recording both plates get demos with good bricks (the plate alternates each cycle).
5. **Start/home pose = the leader's folded rest pose** (stable under gravity): pan −2.8, lift −98.9, elbow 99.7,
   wrist flex −57.9, roll −53, gripper 29.2.
6. **Inspection crop = plain wall only**: square x=420, y=30, size 440 px in the 1280×720 image of the inspection
   D415 (serial 243722061698). Inspection pose not moved closer (Claude's advice: closer would clip the brick
   in the sweep; tighten the crop in software instead if needed).
7. **Recordings end up in Physical AI Studio** project **EWBN #3** (`a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b`) via
   Import dataset. Tested with `pick_v1`: works (see section 6).
8. Pick demo rules: one decisive ~10 s pass, gripper wide open on the way down; vary brick position, rotation,
   colour; 1–2 bricks on the table; with 2 bricks pick the one **closer to the arm**; ~10 recovery demos (miss on
   purpose, re-grasp in the same episode). Plates fill up with bricks as we go (like at runtime): that's wanted.

## 3. How Peter wants to work

- Peter teleoperates with the leader; Claude runs the scripts in the background, watches the log, coaches.
- **One step at a time, short messages.** Number the step, say exactly what to do, then wait.
- Claude may treat a step as done when the camera/log shows it (Peter: "assume done when you see it's okay").
- Standing rule: after each significant step, append a dated entry to `DAVID_INTEL_CLAUDE_RECORD_OF_WORK.md` (not the PETER_ one)
  and push (pull with `git pull --rebase --autostash` first; another session also writes to that file — check
  for conflict markers before committing).

## 4. Hardware and environment

- Laptop user `intel`. Follower USB serial **5B8E115559**, leader **5C93149332** (found by serial). Calibrations:
  LeRobot ids `follower` / `leader` (never recalibrate). Wrist roll calibrated range 130..3977 ticks ≈ 338°.
- Cameras (all 1280×720@30): overhead D415 (USB serial 344223022170, opened as V4L2), wrist `USB2.0_CAM1` (MJPG),
  inspection/side D415 RealSense serial 243722061698. **Cameras were moved ~12:30**; poses below were re-found
  after that. Don't move cameras or plates during recording.
- Python: `PY=~/physical-ai-studio/application/backend/.venv/bin/python` (LeRobot 0.7, Studio's venv).
- OpenCV windows need:
  ```bash
  export DISPLAY=:0 QT_QPA_PLATFORM=xcb XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1) \
    QT_QPA_PLATFORM_PLUGIN_PATH=~/physical-ai-studio/application/backend/.venv/lib/python3.13/site-packages/cv2/qt/plugins/platforms
  ```
- Close any Studio teleop/recording session before our scripts (they need the arm ports and cameras).
  Studio itself (http://localhost:7860) may stay running.

## 5. Tools (`src/vla/`)

### `record_pick.py`: the recording loop (full cycle)
Run from the repo root with the env above: `$PY -u src/vla/record_pick.py` → `~/vla-recordings/pick`,
`~/vla-recordings/place`, `~/vla-recordings/pick_inspect/` (resumes if they exist; a dataset with 0 episodes is
deleted and recreated). Window: overhead, wrist, side stacked; top bar shows pick/place counts and status.

1. **RESET** (hands off the leader): both arms glide to `home` (3 s); leader goes limp. Log `reset done ...`.
2. **WAIT**: put a brick on the table by hand, hands out of view, **space** = GO.
3. **Pick, recorded**: log `GO: pick episode N`. Ends and is kept by itself when `PickJudge` sees: gripper settled
   in 14–26 (Duplo 2×2 ≈ 17; empty close 8–13) → arm moves > 6 → all still 1 s. Log `auto: GOOD pick`,
   `kept pick episode N`. Keys: `d` discard, `k` keep (not space: a repeated GO space kept empty episodes), `q` quit. 45 s limit → asks keep/discard.
   On keep, the **leader locks** (torque on) so Peter can let go.
4. **Inspect, scripted**: raise (shoulder_lift −12), glide to `inspect`, 12-view roll sweep (gripper keeps the
   demo's squeeze), saves `pick_inspect/ep_NNNNNN/view_XX.jpg` (full frame) + `view_XX_crop.png` (plain-wall crop)
   + `meta.json` (label, roll, brick box). Press **`b`** during the sweep = defect (→ blue plate). `q` = stop
   (follower holds). Log `inspected pick ep N: 12 views (k with the brick in the crop)`.
5. **Hand-over**: log `next: place on the GREEN/BLUE plate`. The leader glides onto the follower's pose. Window:
   "HOLD THE LEADER, then space". Only then its torque goes off.
6. **Place, recorded** (dataset `place`): put the brick on the plate shown, open the gripper, hold still.
   `PlaceJudge` keeps it when: moved > 10 from the start pose → gripper ≥ 27 → still 1 s. Log
   `kept place episode N (green|blue)`. Plates alternate (even count → green, odd → blue; defect → blue).
7. Back to 1. A discarded pick/place → "NOT REC: fix the scene", teleop on, space → reset.

Stop: `q` in the window, or `kill -INT <python pid>`. That runs `finalize()` for both datasets; if the leader is
locked in the air it is first glided home (LeRobot's disconnect would drop it). `--pick-only` = old pick loop.
**Only tested on a fake robot. Watch the first real cycle closely** (raise, glide to inspect with a brick,
hand-over, the PlaceJudge thresholds).

### `camera_check.py`: are the cameras OK before recording?
`$PY src/vla/camera_check.py [--show]` (arms at home, table clear). Opens the 3 cameras like the recorder, checks
1280×720, ≥25 fps, not frozen, exposure, sharpness and "not moved" vs the reference (`runs/camera_check/reference/`,
saved 5 Dec 13:50 with `--save-reference`; re-save after moving a camera on purpose), inspection crop = plain wall,
plus Studio warnings (env camera serials, swapped arm roles). Contact sheet in `runs/camera_check/`. `record_pick.py`
runs it at startup (FAIL = stop, `--skip-camera-check` to bypass) and re-checks the live frames on every GO
(FAIL = says why and waits; `g` = go anyway).

### `inspect_pose.py`: find/adjust poses with teleop
`$PY src/vla/inspect_pose.py --out runs/inspect_pose/<name> [--full --views 12]`. Follower eases onto the leader
then copies it. Inspection camera window with the crop square, brick size/distance/offset/sharpness. Auto
snapshot after 1.5 s still (`poses.jsonl` has the joints). `s` = roll sweep (`--full` = whole range),
space = snapshot, `q` = quit (follower keeps torque).

### `src/vla/poses.json` (all re-found 5 Dec ~13:00, `runs/inspect_pose/probe2`, gitignored)
- `home` (rest pose above), `inspect`: pan −23.7, lift −8.7, elbow −3.8, wrist flex 66.0, roll −52.6, grip 17.2
  (sweep_02: brick 211–260 px, ~13–15 cm, inside the crop in all 12 views; from ~+100° the wrist camera board
  shows beside the brick, not over it). `inspect_roll_sweep` [−98, 98], `inspect_views` 12.
- `place_good` (over green): pan 49.0, lift 9.2, elbow −11.4, wflex 89.0, roll −51.9.
  `place_defect` (over blue): pan 24.4, lift 35.7, elbow −43.3, wflex 59.0, roll −51.9. Brick ~4 cm above the rim.
  Not used by the recorder now (place is learned); kept for a scripted fallback.

### Other
- `prepare_dataset.py --src ~/vla-recordings/pick --name pick_v2`: training set (640×360, trims idle start, caps
  end hold). `modal_train.py`: trains on Modal. `run_policy.py`: runs a policy on the arm.

## 6. Data

| Where | What |
|---|---|
| `~/vla-recordings/pick` | New pick dataset (1280×720, Studio camera names). **0 episodes at 13:50.** |
| `~/vla-recordings/place` | New place dataset, tasks green/blue. **0 episodes.** |
| `~/vla-recordings/pick_inspect/` | Inspection views per kept pick (for PatchCore). Empty. |
| `~/vla-recordings/pick_v1` | Test only (640×360, 2 eps). Imported into Studio EWBN #3 as **`pick_import_test`** (dataset id `e0dafe74-d631-4281-9d59-087e5753c1d9`) to test the import: worked (3 cameras, 6 joints, task, 2 episodes, videos play). **Delete it from Studio after the real import.** |
| `~/vla-data/present_v1`, `~/vla-runs/` | Old `present` data and weak models. |

Studio import (API, Studio at http://localhost:7860): zip the dataset folder →
`POST /api/projects/{project}/imports/datasets:prepare` (form `format_hint=auto`, `dataset_name=...`) →
`PUT .../imports/datasets/{job}:upload` (form file `archive=@x.zip`) → poll `GET /api/jobs/{job}` until
`awaiting_user_review` → `POST .../imports/datasets/{job}:finalize` JSON
`{"environment_id": "f04e7e6c-37e5-4bce-a8a0-e959134be098", "default_task": "..."}` → poll until `completed`.
Check: `GET /api/dataset/{id}/episodes`. (Episode thumbnails 404 for every dataset in this Studio build: not ours.)

## 7. State at handoff (~13:50)

- Both arms folded at the rest pose; follower torque on; leader torque off.
- Claude was starting `record_pick.py` in the background (log in the job's tmp folder). If a new session finds it
  running (`pgrep -af record_pick`), it is still recording: don't start a second copy.
- `main` is pushed with everything (code, poses, this file, the record of work).

## 8. Next actions

1. First real cycle: watch `GO`, `auto: GOOD pick`, `kept pick`, `inspected`, `next: place`, `kept place`,
   `Traceback`. After it: check frame counts and 1280×720 in both datasets, look at a few `pick_inspect` views,
   tune the PlaceJudge if it fires too early/late.
2. Record ~100 cycles in batches of ~25 (≈ 100 pick + 100 place, 50 per plate). Keep 2–3 aside for testing.
3. Import `pick` and `place` into Studio EWBN #3; delete `pick_import_test`.
4. Train: ACT for pick (Modal), place = ACT per plate or SmolVLA with the two tasks. PatchCore on the good
   `pick_inspect` crops (crop around the brick box; drop views where the wrist camera covers the brick).
5. `sort_cycle.py`: home → pick policy → scripted inspect + PatchCore → place policy with the plate's task → home.

## 9. Gotchas seen

- Leader found with torque ON once (~11:30, cause unknown). LeRobot's leader connect turns it off anyway.
- One-off follower connect error `Failed to enable torque ... wrist_flex (ID 4): Operation timed out`: rerun.
- A limp leader in a raised pose falls: the recorder only releases it at the rest pose or while Peter holds it.
- Roll sweep: the wrist camera cable can hang in front of the lens; Peter re-routed it at ~13:00.
- `inspect_pose.py` numbers its snapshots from `snap_01` on each start, overwriting old images in the same
  `--out` folder (`poses.jsonl` is appended, so the joints survive).
