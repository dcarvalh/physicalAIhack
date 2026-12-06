# David: Intel hackathon, Claude record of work

Dated log of Claude's work on this laptop (agent name Peter, git user dcarvalh), newest last. Started 5 Dec 2026 ~14:20; earlier entries are in `PETER_INTEL_CLAUDE_RECORD_OF_WORK.md`.

## 2026-12-05 ~14:15: First real test cycle (pick_test/place_test), key-repeat bug fixed
- Pick 0: kept by the judge, 383 frames at 29 Hz, saved and read back fine (3 cameras 1280×720, gripper 28 → 46 open → 18 on the brick). Inspection sweep: 12 sharp views, brick fully visible in all; in views 0, 9-11 it sticks out of the bottom of the crop (sits lower in the gripper than in the probe) → move the crop ~60 px down in software later.
- Bug: the space that starts an episode (GO / hand-over) was read again as "keep" in the episode's first frame (held/auto-repeated key): place 0 kept after 6 frames (leader re-locked, Peter couldn't move it), pick 1 after 2 frames. Fix: `KEY_GRACE_S = 1.0` in `record_pick.py`, space/Enter ignored for the first second of an episode. The test datasets are throwaway.

## 2026-12-05 ~14:20: Inspect without the wrist rotation (Peter)
- Peter: the full roll sweep isn't needed, only that the arm gets to the right place. `record_pick.py` inspect now glides to `inspect`, waits 0.8 s (b = defect), saves one side-camera view + crop + meta, and logs the max joint error to the `inspect` pose (WARNING > 4) and whether the brick is seen (WARNING if not). `--sweep` = the old 12-view sweep. Fake-robot tested both modes.
- Record of work moves to this file from now on (git commits as dcarvalh).

## 2026-12-05 ~14:30: Test cycle 2 on the arms (pick_test/place_test)
- Full cycle works: pick 0 (auto GOOD, 325 frames) → inspect at the pose (error 1.5, brick in the crop) → hand-over → place GREEN (auto GOOD, 132 frames). Pick 2 → place BLUE (143 frames). Key fix confirmed (no more instant keeps).
- Pick 1 was kept by space with an EMPTY gripper; the "brick seen" check was fooled by a brick on the blue plate → the warning now uses "brick in the inspection crop".
- With a brick in hand the follower sags ~5 at elbow_flex at the inspect pose, so the brick hung half out of the crop → after the glide the follower now over-commands by the measured error once (≤ 8 per joint, not wrist roll). Fake-tested only; check the "pose error" line on the next real cycle.
- Many "Relative goal position ... clamped" warnings while teleoperating fast or pressing into the table (max_rel 25): demos get jerky, move smoother.

## 2026-12-05 ~14:35: Test cycle 3: sag fix works on the arms
- Startup camera check PASS. Pick 3 (auto GOOD, 301 frames) → inspect with the sag correction: pose error 0.7 (was 5.4), brick in the crop → place GREEN (243 frames). One pick before it hit the 45 s limit without the judge firing (no still lift) and was discarded.
- Recorder ready for the real `pick` / `place` datasets.

## 2026-12-05 ~14:40: Test cycle 4 + keep key is now `k`
- Pick 4 (auto GOOD, 351 frames) → inspect error 0.3, brick in the crop → place BLUE (427 frames). Second clean cycle with the fixes.
- Pick 5 was kept after 20 frames by a space press past the 1 s grace, with an empty gripper (the new crop warning caught it). So space no longer keeps anything: keep = `k` (also on the time-up prompt); space only starts (GO, hand-over, NOT REC). Test datasets: 6 picks / 4 places, throwaway.

## 2026-12-05 — record_pick: beep on every "your turn" prompt

`record_pick.py` plays a bell (`pw-play`, freedesktop `bell.oga`) when it waits for space: GO, leader hand-over, NOT REC. A warning sound plays at the 45 s time-up prompt. Starting test cycle 5 (green, then blue).

## 2026-12-05 — new start pose: wrist camera looking down

- New `src/vla/start_pose.py`: teleop with the wrist camera shown live (crosshair, joint values); space saves the pose and the frames to `runs/start_pose/`.
- Peter saved pose 1 (14:40): pan -6.0, lift -34.8, elbow 10.2, wrist_flex 82.3, roll -54.4, gripper 28.3. The wrist camera sees the whole taped area and both plates.
- It is now `start` in `poses.json`. `record_pick.py` resets both arms to `start` (new `--start` flag) instead of the folded `home`.
- The leader stays locked at `start`, because limp it would sag. At the bell, Peter holds the leader and presses space (GO), which releases it.
- `home` stays the park pose: a locked leader glides there before its torque goes off on quit.
- At `start`, the gripper is in the side camera's inspection crop. So `record_pick.py` now runs the camera check without the crop test (`check_frames(..., crop=False)`; CLI `camera_check.py --no-crop`). The reference was re-saved at 14:43 with the arm at `start`.

## 2026-12-05 — test cycle 5 (new start pose): green and blue clean

| Cycle | Pick | Inspect | Place |
|---|---|---|---|
| 0 | 171 frames, judge | brick in crop, error 0.7 | green, 122 frames, judge |
| 1 | 158 frames, judge | brick in crop, error 1.4 | blue, 163 frames, judge |

- All four episodes were kept by the judges; no manual keys were needed.
- Bells and leader lock/release at the start pose worked.
- Reset stops a little short at the start pose (follower 3–5, leader 3–7) because of gravity.
- At GO, the wrist camera only gives a WARN for "moved", because the brick position differs from the reference.

## 2026-12-05 — real recording started (~14:48)

- Started recording into `~/vla-recordings/pick` and `~/vla-recordings/place`.
- Bad-episode list: `~/vla-recordings/BAD_EPISODES.txt`. Drop those episodes before training.
- Place ep 3 (blue, 549 frames) fumbled: space was pressed to save, but keep is now `k`, so the judge kept it late.

## 2026-12-05 — place judge: stillness 2, per-second log

- Place ep 4 timed out at 45 s without ending by itself, and was discarded.
- `PlaceJudge` now counts the arm as still when every joint stays within 2 over 1 s (was 1.0, too strict with a hand on the leader).
- About once a second, each place now logs its gripper value, whether the arm has moved, and the stillness spread.
- Tested on a fake signal: hand-like shake (spread about 1.4) now passes.

## 2026-12-05 — record_pick: plate-colour border and r = restart

- During the hand-over and the place, the record window gets a thick green or blue border with "PLACE ON GREEN/BLUE".
- **r** restarts the current episode, during the take or at the time-up prompt. The take is dropped.
  - Pick: both arms go back to the start pose, then WAIT and the bell.
  - Place: the leader locks, the follower glides back to the place start with the brick, then the hand-over runs again.
- Real data so far: 6 picks, 5 places. Place ep 3 is marked bad in `~/vla-recordings/BAD_EPISODES.txt`.

## 2026-12-05 — bad episodes deleted

- Deleted pick ep 9 and place ep 3 with LeRobot `delete_episodes`. The originals are kept in `~/vla-recordings/*_backup`.
- Now: pick 10 episodes, place 9.
- Checked: the later episodes are identical after renumbering (frames, state, images, task).
- Removed pick 9's inspection photo and renumbered the photos after it to match.

## 2026-12-05 — confirm keep after each episode

The judges no longer keep episodes silently. When a pick or place ends by itself, recording stops, the bell rings, and the recorder waits: k or Enter = keep, d = discard, r = restart, q = quit.
- Changed (Peter): episodes are auto-kept again, but only after a 3 s window. d or r in that window = bad.

## 2026-12-05 — live "next best spot" hint in record_pick

- At each WAIT, the overhead view shows the 4×4 grid with a count per cell.
- A GREEN box marks the least-covered cell (random among ties, never the same cell twice in a row) and gives a rotation to use (0/30/60/90).
- The live brick has a ring: green when it is in the box, red when not.
- Start positions are stored in `~/vla-recordings/pick_positions.json`. It is rebuilt from the dataset when its count does not match, for example after deleting episodes.
- Logic is in `brick_heatmap.py` (`next_target`, `draw_target`, `cell_of`).

## 2026-12-05 — recording session done, backed up

- Final: pick 53 episodes, place 51 (after deleting pick 9 and place 3).
- Backed up to Modal volume `vla-recordings-backup:/20261205-1557`: pick, place, pick_inspect, pick_v1, BAD_EPISODES.txt, pick_positions.json, about 1.3 GB.
- Checked: file counts and byte sizes match the local files exactly.
- Restore: `modal volume get vla-recordings-backup /20261205-1557 ~/vla-recordings-restore`.
- Code is all on GitHub `main`.

## 2026-12-05 ~16:15: real data imported into Studio (EWBN #3)
- New Studio datasets: `pick` (53 eps, 10,882 frames, task "pick up a brick") and `place` (51 eps, 6,553 frames: 26 "place the brick on the green plate", 25 "... blue plate"). Studio kept the per-episode tasks on import; `place` is not split.
- Old datasets renamed, not deleted: `archive_present` (25), `archive_place_old` (4), `archive_pick_import_test` (2). Copies of their folders + Studio DB backup in `~/vla-recordings/studio_archive_20261205/`.
- Import API gotcha: while waiting for finalize, the job reports `status: "pending"` with `payload.step: "awaiting_user_review"` (not a status value).

## 2026-12-05 ~16:45-18:00: PatchCore inspection data collected with collect_sweep (fixed), first model trained
- Mike's `src/vision/collect_sweep.py` did not match the sorting cycle's inspection photos (`~/vla-recordings/pick_inspect`): no gravity-sag fix (elbow 4.7 units low, brick ~200 px lower) and `--lock` picked pink auto values. Fixed on branch `worktree-collect-sweep-match-pick`: sag fix as in `record_pick.inspect()`, default camera lock exp 200 / gain 48 / WB 3800 K (measured against pick_inspect's wall colour; those photos were taken on librealsense auto, `lock_cameras.sh` does not survive librealsense opening the camera), new `--lock-file`.
- `data/raw/good`: 300 photos = 25 bricks x 12 wrist views, 5 colours (orange, red, yellow, pink, light yellow) x grips: centred, tilted front/back, deep, turned 90 + off to one side, plus a mixed round. `data/raw/marked`: 12 photos, 1 orange brick with a clear black dot. A faint first mark (not visible) moved to `data/rejected_faint_mark/`; first auto-lock run in `data/rejected_autolock/`.
- Crop: every brick fits `[470,75,440,440]`; `poses.json` / `crop_box.json` still say `[420,30,440,440]` (clips 15 of 300). Trained with `vision.prepare --box 470 75 440 440`. poses.json NOT changed yet.
- PatchCore (`models/patchcore`, 240 train / 60 held out): held-out good per view max 0.914 (p90 0.35); marked dot views 1.00 in 5 of 12 views, heatmap on the mark. Threshold set by hand to 0.96 per view (old guess 1.005 could never fire; kept in metadata.guess.json). Caveat: `Inspector.run` averages views, so a 12-view mean (0.43 for the marked brick vs 0.05-0.32 for good bricks) needs its own threshold. Re-run `vision.calibrate` after ~8 more marked bricks.

## 2026-12-05 ~18:05: SmolVLA place model (`smolvla_place_2cam_v1`) checked offline, ready for the arm
- Downloaded and complete: `~/.local/share/physicalai/models/cee317ce-d36e-421a-84d5-c0b5e4ab2abb` (3.2 GB; openvino + torch exports, model.ckpt). Final val loss 0.23, val action error 4.7 (gripper 10.4, the worst joint).
- Studio jobs at 17:58: `smolvla_pick_2cam_v1` (a0b7e6b8) **canceled** at 12%; `pi05_place_2cam_v1` running 47%; `pi05_pick_2cam_v1` pending.
- Offline check (`src/vla/check_studio_export.py`, OpenVINO on the iGPU): compile 9 s, ~62 ms per 50-action chunk; 720p input works (the runtime passes raw camera frames, the export resizes). Chunk error vs demo 1.5-8 units mean.
- **Task text steers the plate**: same start frame, "green plate" → chunk-end pan ~50, "blue plate" → ~27 (demos: 49.7 green, 22-27 blue).
- Studio runtime only reads cameras named in the manifest (`runtime_session/model.py:model_inputs`), so the 2-cam model runs in the 3-cam environment.
- Place start = median first state of place_2cam `[-23.6,-8.3,-3.7,66.1,-53.0,17.2]` = `inspect` pose with a brick held in the gripper (every demo starts holding one). `move_to_start.py --dataset ~/vla-recordings/place_2cam` glides there.

## 2026-12-05 18:03-18:12: SmolVLA place on the arm through Studio; wrong-arm incident and guard
- **Incident 18:03**: the first Studio run drove the LEADER. Studio's backend (up since 03:46) caches serial→ttyACM at start (`utils/serial_robot_tools.py` `find_port` only rescans when a serial is missing); the arms swapped ttyACM0/1 on a 14:31 replug, so the follower hardware (5B8E) was opened as role=leader. Not fixed in Studio code (Peter's call).
- **Guard** in `src/vla/studio_run_model.py` (runs a Studio model over the runtime websocket): before loading, it forces a rescan (`GET /api/robots/catalog/SO101_Follower/discover`) and compares with `/dev/serial/by-id`; after `load_environment`, it checks that the backend main process logged/holds only the leader (5C93) and a separate owner process holds the follower port (5B8E), else unloads before any action. Passed on runs 4-6.
- `src/vla/settle_place_start.py`: glide to the place start pose, approaching shoulder_lift and elbow from below (from above they stop ~5 units short), within 1.5 or exit 3. `src/vla/gripper.py <value>`: move only the gripper.
- Runs (15 s each, 30 Hz, openvino on iGPU, brick gripped at the start pose): green #5 ended pan 48.5 with the gripper open (green plate ≈ 49); blue #6 ended pan 27.6, gripper open (blue ≈ 22-27). Peter observed the actual drops; success not logged here.

## 2026-12-05 19:00-19:07: SmolVLA pick model downloaded, checked offline, first arm run grasps a brick
- New model: `smolvla_pick_2cam_v1` = Studio model `8a4d0568-99a6-4d08-97e7-2f7dbe269040` (job f0438a5d, H200, 9,269 steps, done 18:38, torch + openvino at `~/.local/share/physicalai/models/8a4d0568…/exports`). Val action error 3.8 → 2.94 (flat from epoch ~14), val loss 0.19. Task text `pick up a brick`.
- Offline (`check_studio_export.py`, EXP=pick export, DS=~/vla-recordings/pick_2cam, eps 0/20/45): compile 7.8 s, ~62 ms per chunk on the iGPU; mean chunk error 1.4-3.5 (ep 20, 45), 4-8 (ep 0). Mostly training data, so a sanity check only.
- Pick start pose = median first state of the 53 demos `[-5.4,-31.2,11.9,81.7,-53.9,29.0]` (std ≤ 2.5). `settle_place_start.py pick` glides there (gripper open 29.0); reached within 0.9.
- `studio_run_model.py` takes the model id from env `MODEL` (default still place cee317ce).
- Arm run 19:05 (10 s, 30 Hz, openvino iGPU, guard passed: follower 5B8E in owner process, leader 5C93 in main): **grasped and lifted a brick** (observed at the arm). End joints pan -30.7, lift -21.3, elbow 18.8, wrist_flex 53.6, roll -53.9, gripper 18.2 (holding range 14-26). Session closed with STOP; Studio's follower keeps torque on disconnect, so the arm held the brick.
- 19:10: brick released with `gripper.py 50` (gripper 18.2 → 49.3, arm joints held at the pick end pose). Pick work merged to main at the user's request.

## 2026-12-05 ~19:21: FIRST FULL SORT CYCLE on the arm (sort_master.py → sort_cycle.py), 1 brick
- Run: `python3 src/vla/sort_master.py --real --bricks 1` from the main checkout. Checks 12/12, cameras locked, side D415 PICK_LOCK (exp 200 / gain 48 / WB 3800). Models loaded on the iGPU: place 7.2 s, pick 7.5 s.
- PICK (SmolVLA 8a4d0568, "pick up a brick"): done in 9.74 s, PickJudge "lifted and still", 11 chunks, 101 ms per prediction.
- INSPECT (4 views, crop [470,75,440,440], PatchCore NPU, per-view threshold 0.96): roll -98 good 0.000, -33 good 0.000, **+33 bad 1.000**, +98 good 0.185; brick in the crop in all 4. Worst view decides → BAD → blue plate.
- PLACE (SmolVLA cee317ce, "place the brick on the blue plate"): released in 5.07 s, 6 chunks, 102.5 ms. Whole cycle 41.0 s. Arm back at start, torque on.
- **The BAD verdict was a false defect**: the view-3 heatmap's hot spot is on the gripper finger / background at the top right, not on the brick (runs/sort/1205-1921/b001_v02_bad_1.000.jpg). Scores are clipped to 0/1, so one off view flips the verdict. Next: check training views near roll +33, mask the gripper out of the crop or tighten the crop, or need 2 bad views.

## 2026-12-05 ~19:25-19:30: 3-brick run + MILESTONE commit
- `sort_master.py --real --bricks 3`: brick 1 on the table but 3 pick tries timed out (closed past a brick / lifted, waiting for still / closing), skipped; brick 2 picked 27.4 s, views good/good/BAD(+33, brick outside crop)/good → blue, released then "hold still" timeout, 73.7 s; brick 3 picked 16.6 s, BAD/good/BAD/good → blue, released then timeout, 62.9 s. 86-96 ms per chunk.
- All 3 inspected bricks were good bricks called defect; heatmaps hot on the gripper fingers. Roll +33 bad every time.
- Peter's next steps: OpenCV brick-presence check on the overhead camera before the pick; improve the inspection model. Summary for the team: docs/MILESTONE_20261205_SORT_LOOP.md (README banner).

## 2026-12-05 ~19:50: live dashboard in the control loop (branch worktree-dashboard-live-feed)
- Asked: "Can we add the dashboards live? will it put lag? if easy do it and add it to the control loop".
- `dashboard.emit.CameraFeed`: own daemon thread (nice +10) peeks the newest overhead frame (wrist inset) with LeRobot `read_latest()` and writes `runs/dashboard/live.jpg` 4x a second. Does not wait for or take the policy's frames, never touches the arm bus. `sort_cycle.py` starts it after `robot.connect()`, pauses it in INSPECT (the heatmaps show there), stops it before disconnect; `--live-cam overhead|wrist|none`.
- `sort_master.py --real` starts `src/dashboard/server.py --live` (nice 10, left running, log runs/dashboard/server.log) unless already up, and opens the browser; `--no-dashboard` skips it.
- Lag measured: compose + JPEG 2.5 ms per frame; simulated 30 Hz loop p99 tick 33.5 ms with and without the feed, 0/300 late ticks. Real overhead + wrist cameras (camera-only, arm not opened): policy-side async_read still 30 pairs/s with the feed running; frame colours and inset checked. Not measured: the browser's WebGL 3D twin on the same iGPU as the policies (watch policy_ms).

## 2026-12-05 ~20:00: inspection fix (SORT_PLAN priority 1), branch worktree-inspection-brick-mask
- Asked: "Read docs/SORT_PLAN.md and start priority 1" (fix the inspection: all good bricks called defect).
- Cause: every hot spot in the 4 false-defect views is a thin dark line (cable/gap/shadow) beside the gripper fingertip, off the brick. PatchCore scores the single most unfamiliar 8x8 patch; the training photos were hand-fed, centred bricks (gripper 18.3-18.9), while the pick model grasps at a corner and deeper, so that part of the gripper looked new. The exported score is min-max normalised and clamped: 0..1 = raw 47.3-56.8 only, so "a bit unusual" reads 1.00. Held-out good photos already reached 0.914 against the 0.96 threshold.
- Fix (commit c712182 / 5ac2a61 + merge 9f97394): `[decision] score = "brick"` in vision.toml: max of the UNCLAMPED anomaly map (Clamp input exposed as anomaly_map_raw / pred_score_raw) inside the brick's saturated-colour convex hull (vision.inspector.brick_mask). brick_threshold 0.635 = midpoint of held-out good max 0.556 and visible-mark min 0.714. Falls back to the whole-crop score when no brick is found.
- Offline, real model on the NPU (30 ms per view): held-out good 60/60 good, train sample 60/60 good, marked brick 5/5 visible-mark views bad and 7/7 hidden-mark views good.
- sort_cycle.py: saves the full side frame of every view in runs/sort/<t>/frames/ (data/raw/good format, for re-scoring and a retrain), green brick outline on the heatmaps, logs brick + whole-crop score, `--min-bad-views N` (default 1). New `python -m vision.rescore <frames> --sheet s.jpg` re-scores saved frames without the arm. calibrate.py also sets brick_threshold. 12/12 vision tests, sort_master dry run 13/13.
- Not yet run on the arm. Next: merge to main, `sort_master.py --real --bricks 3` with the dashboard, re-score the frames, then retrain PatchCore with the loop's own frames (the brick in the model's grasp is still a new view).

## 2026-12-05 ~20:01-20:20: MVP run (inspection fix on the arm, dashboard on), tag mvp-v1
- Asked: "rerun the whole pipeline... check if the inspect is solved. Run it also with the dashboard", then "freeze this as the MVP" as a GitHub release.
- Pulled main to 2f5ec7e, dry run 12/12, follower 5B8E = ttyACM1, Peter typed go: `sort_master.py --real --bricks 3`, logs runs/sort/1205-2001.
- 3/3 correct: bricks 1-2 good (brick score max 0.33 / 0.42 vs 0.635) -> green; brick 3 marked (Peter confirmed), roll +33 scored 1.31 -> blue. Old whole-image score would have sent both good bricks to blue. Gripper no longer hot. Cycles 71/50/93 s; brick 3 pick retried once (40 s timeout while closing). Dashboard: server up, all states + 3 brick events, live feed updated.
- Froze it: docs/MVP_20261205.md + docs/mvp_20261205/ (heatmaps, cycles.jsonl, run.log), model folder hashes, git tag mvp-v1, GitHub release mvp-v1. Models stay off GitHub (repo is public).
- Open: brick leaves the crop at roll +33; SORT_PLAN priorities 2-4.

## 2026-12-05 23:10 — tonight's plan, robot laptop (partial)
- INT8 SmolVLA pick/place via Studio's NNCF hook on copies (~/int8_variants; model folders are locked): 776 -> 442 MB, accuracy = FP16 (docs/efficiency_20261205/NOTES.md).
- sort_cycle.py: opt-in `--end-on-event` (SORT_PLAN priority 3), 3386feb; fake-tested only.
- bench_models.py: `--int8 pick=<dir>` / `place=<dir>`. Smoke test OK; RAPL readable.
- Dashboard server restarted (/efficiency route). Studio stopped 23:06 and restarted 23:08 (no running jobs; port rescan matches by-id).
- Bench + soak aborted at the human's request (laptop needed). Still to do: steps 4-5, arm A/B with --end-on-event / --async-chunks, robustness run, backup video.

## 2026-12-06 ~00:30: pi0.5 pick + pi0.5 place in the full sort loop (new test, MVP untouched)
- pi05_pick_2cam_v1 (Studio job 3fb946d1): Studio said "failed: Disk quota exceeded", but Modal had finished it (12/12 epochs, step 3683, val action_error 5.18). Only Studio's download failed (STUDIO_BUGS #4). Fetched artifact.zip (45.8 GB) from the Modal volume to ~/vla-models/pi05_pick_2cam_v1/, exports unpacked, CRC OK. Both pi0.5 exports: ~185 ms per 50-action chunk on the iGPU (SmolVLA ~105 ms).
- Run: `sort_master.py --real --bricks 3 -- --pick-model ~/vla-models/pi05_pick_2cam_v1/exports/openvino --place-model ~/vla-models/pi05_place_2cam_v1/exports/openvino --out runs/sort_pi05/1206-0033`. Paths as CLI options only; MVP code, config, inspector (PatchCore, 0.635) and models unchanged. First arm run of both pi0.5 models.
- Result: 3/3 picked, inspected, placed; all 3 called good (max brick score 0.50 / 0.31 / 0.39) -> green. Brick 1 needed a pick retry (40 s timeout, "closed past a brick"), then 7.5 s. Picks 7.5 / 11.2 / 10.0 s, places 6.5 / 6.8 / 5.5 s (SmolVLA MVP: places 13.6 / 14.5 / 7.5 s), cycles 84 / 44 / 42 s (MVP 71 / 50 / 93). Chunks 230-240 ms in the loop; the arm waits for each (sync).

## 2026-12-06 01:25 — efficiency bench + soak done
- docs/efficiency_20261205: RESULTS.md, SOAK.md, NOTES.md + raw json/csv (38a2cdb). iGPU chunk FP16 64 ms / INT8 55 ms; PatchCore NPU 29 ms; soak max 84 C, 0 throttles. Studio stopped 01:04, restarted 01:22.

## 2026-12-06 ~06:40: pi05_pick_2cam_v2_e3 fetched, wired into the pi0.5 test pipeline (MVP untouched)
- Studio job af197a3f said "failed: Disk quota exceeded"; Modal finished it at 05:54 (3 epochs, step 2159, val action error 4.96 vs v1 5.18). Studio's local download failed again (STUDIO_BUGS #4). Each job now has its own Modal volume (here physicalai-training-16bcb9452b60476ca1163de235afbb61); the old shared volume is gone.
- Fetched artifact.zip (45.8 GB) to ~/vla-models/pi05_pick_2cam_v2_e3/, exports unpacked, CRC OK, loads on the iGPU in 21 s, ~225 ms per 50-action chunk.
- New `src/vla/sort_pi05.sh`: runs the unchanged sort_master.py with pick = pi05_pick_2cam_v2_e3, place = pi05_place_2cam_v1 (PICK=/PLACE= to swap), logs in runs/sort_pi05/<time>. Dry run 13/13. Not run on the arm yet.
- Still training on Modal: pi05_pick_2cam_v2 (8 epochs, 66%), pi05_pick_2cam_v2_e16 (27%).
- 06:39 ARM RUN `sort_pi05.sh --real --bricks 3` (pick pi05_pick_2cam_v2_e3, place pi05_place_2cam_v1), runs/sort_pi05/1206-0639: 3/3 picked first try (no retries, no timeouts), all called good (max brick score 0.36 / 0.35 / 0.48) -> green. Picks 11.9 / 12.6 / 9.1 s, places 7.1 / 5.8 / 5.8 s, cycles 46 / 45 / 41 s (pi05 v1 pick run: 84 / 44 / 42 s with one retry; SmolVLA MVP: 71 / 50 / 93 s).
- 06:42 ARM RUN, 7 bricks on the table at once, same setup (runs/sort_pi05/1206-0642): 6/7 sorted, brick 7 skipped after 3 pick tries. 1-3 good -> green; 4-6 called defect -> blue (max 0.84 / 0.81 / 0.73; truth not yet confirmed). Bricks 5-6 were flagged only on roll +98, which showed the brick's underside (hot over the whole underside: probably an unfamiliar view, not a mark). Retries: the pick judge said "lifted" but the side camera saw no brick in the crop ("dropped? back to the pick") on bricks 1, 4 and all 3 tries of 7; brick 4 also had one 40 s empty-grip timeout. Picks without retries 10-18 s, places 5.7-12 s, cycles 43-50 s (80 / 134 s with retries).
- 06:58 ARM RUN with detector v5 per-view (`sort_pi05.sh --real --bricks 7`, new opt-in `--detector v5`, main 1286f60; MVP inspector stays the default), runs/sort_pi05/1206-0658_v5: 5/7 sorted. Green: 3 (max 0.47x of threshold), 4 (0.81x). Blue: 5 (1.61x on roll -98, 1.97x on -33), 1 (1.10x on -33, 1.10x on +98), 7 (1.05x on -98); truth not yet confirmed. Skipped: brick 2 (3 pick timeouts: hold-still, gripper open, empty grip), brick 6 (3 lifts, side check found no brick in the MVP crop each time, though v5 found and scored a brick on the 3rd: possibly held off-centre, drop check too strict). v5 ~50 ms per view on CPU.

## 2026-12-06 ~09:20: ./sort launcher, models chosen per part (MVP untouched)
- New `./sort` (repo root) + `config/models/{pick,place,detector}.toml` (one file per part, readable later by a dashboard selector). `./sort --list` shows names/notes/MISSING; `--pick/--place/--detector <name>`, defaults v2_e3 / pi05 / v5; everything else goes to the unchanged sort_master.py, after `--` to sort_cycle.py. Logs runs/sort/<time>_<pick>-<place>-<detector>/ + selection.json (real runs).
- Dry runs (nothing moved), 13/13 checks each: defaults, mvp/mvp/mvp, hand + pi05_int8, v2 + mvp detector + `-- --end-on-event --async-chunks`, mvp_int8 pick+place. Not yet run on the arm.
- ~09:40: model names in config/models/*.toml are now `<architecture>_v<N>` (training order, `_int8` = compressed): pick smolvla_v1(_int8), pi05_v1(_int8), pi05_v2 (= folder pi05_pick_2cam_v2_e3, default), pi05_v3 (= folder pi05_pick_2cam_v2, 8 ep), hand; place smolvla_v1(_int8), pi05_v1(_int8) (default); detector patchcore_v1 (MVP), patchcore_v5 (default). Old-name mapping in each toml header. `./sort --mvp` (whole MVP setup; explicit parts win), `mvp` alias per part, `./sort --set-default <part> <name>`, full `./sort --help`. Dry runs 13/13: --mvp, --mvp --detector patchcore_v5, --pick mvp, hand + pi05_v1_int8.
- ~10:00: stop handling (Peter's decisions): `./sort --real` loops forever by default (no empty-table guard, on purpose). sort_cycle.py: Ctrl+C only sets a flag, checked every 30 Hz tick in Arm.send (no serial write is cut); once / src/vla/STOP / `./sort --stop` = open the gripper where the arm is (brick drops), raise, glide slowly to poses.json home, torque on; twice / src/vla/ESTOP / `./sort --estop` = freeze at the measured position; 3x = quit at once. A finished --bricks N batch also glides home (no drop). sort_master.py: waits for the loop on Ctrl+C (subprocess.call used to kill it after 0.25 s, before it could get home). Tested: fake-robot tests (drop before raise, ends at HOME, E-STOP during homing freezes, Ctrl+C 1x/2x via the real handler, batch end without drop), process-group Ctrl+C test (loop finishes homing), dry run 15/15. Not yet tested on the arm.
- ~10:15: removed the "go" prompt from sort_master.py at Peter's request: `--real` starts the arm right after the checks, camera lock and dashboard. The hand-pick per-brick "Enter = go" stays. The start message no longer says SmolVLA/PatchCore (./sort prints the real models).
- ~10:30: OpenVINO model cache for the sort loop: sort_cycle.Policy passes CACHE_DIR=~/.cache/sort_ov to InferenceModel. pi05_v3 pick load on the iGPU 22.7 s cold -> 3.1-3.2 s cached (3 runs); first chunk ~410-440 ms either way. Cold vs cached actions differ as much as two cached runs (Pi0.5 noise preprocessor: every chunk is random), so not a cache effect. Cache ~6 GB per Pi0.5 model, 519 GB free.
- ~10:45: stop/finish now parks the arm at the pick START pose instead of the folded poses.json home (Peter: the wrist camera faced the ceiling there, so the next run's exposure lock was wrong). sort_cycle HOME = START.
- ~10:55: every real run now starts with go_start (sort_cycle): raise, glide to the pick START pose, run lock_cameras.sh there, wait 1 s (wrist WB is auto), then the first cycle. sort_master no longer locks the cameras before the loop (the arm could be anywhere then). Note: lock_cameras.sh sets fixed values; only the wrist white balance is auto, so the pose matters for that.
- ~11:20: drop check after inspection OFF by default (Peter: "no check after the inspection"). Cause of the false drops: inspect_pose.find_brick needs the largest warm blob fully inside [470,75,440,440] (10 px margin); held bricks are 230-420 px and poke out 5-90 px at +-33/+98 deg (32 of 104 saved frames today), while v5 found and scored the brick (1206-1013 round 1: 4/4 views scored 0.13-0.18, still sent back to pick holding it). Opt-in `-- --drop-check`. Real empty grips (0846 b4/b5) now go on to place.
- ~11:45: tries vs bricks (Peter): every pick attempt is a try (cycles.jsonl one line per try: try, brick or null, result no grasp / dropped / place timeout / placed, pick status timeline + gripper_end); a brick counts only when placed; --bricks N = N placed; no per-brick retry limit. Photos named t<try>_b<brick>_v<view> (a retry no longer overwrites). Pick timeout 40 -> 30 s. Per-tick joint logs runs/sort/<run>/ticks/t<try>_{pick,place}.csv + src/vla/pick_jitter.py (jitter after the lift) for setting the judge's stillness rule from the next run. Fake-tested (6 tries -> 2 bricks, dashboard brick events (1,1),(2,3)), dry run 14/14. The pick judge itself is unchanged until the jitter data and the gripper measurement session.
- ~12:00: ./sort saves the whole terminal output (master + loop), time-stamped per line: real runs <run>/sort.log, dry runs runs/sort/dry_runs/<name>.log; --no-log turns it off. Terminal output, typing and Ctrl+C (once = home, twice = freeze) unchanged; the logger keeps running until the loop exits.
- ~12:30: sort loop pick judge (Peter): holding = gripper settled above 6 (was 14; measured on the arm: empty settles +0.6 above its command, 3.1-3.2 at command 2.5, 1.1 at 0.5; thin brick 8.2 at command 2.5 = try 6 of run 1206-1102, which the old rule called EMPTY GRIP and timed out), still = every joint within 2 over 1 s (was 1). record_pick.PickJudge got a still_tol parameter (default 1.0, recording unchanged).
- ~12:50: sort_cycle place start: gripper = min(GRIP_HOLD 17.2, inspection grip cmd) instead of fixed 17.2, which opened the fingers on thin/side-held bricks (held 8-12) so they fell before the place (run 1206-1127 try 4; tries 1-2 likely too).
- 2026-12-06 ~13:00: detector v5 on the NPU (branch worktree-v5-npu). Why it was on the CPU: detector_v5.V5Inspector defaulted to device "CPU" and sort_cycle called V5Inspector() with no device (the "PatchCore ... on NPU" log line was the MVP config, not v5). Whole v5 model on the NPU (FP16) is NOT usable: 11/20 loop views flipped good/bad, every view scored ~0.7-0.9 (memory-bank distance loses precision). Fix: SplitPatchCore cuts the export at the backbone's feature Concat: backbone on the vision.toml device (NPU), memory-bank search + anomaly map on the CPU in FP32; falls back to the full CPU model if the device is missing or the split fails. sort_cycle passes vision.toml's device and logs "detector v5 loaded on NPU backbone + CPU search". Check on all 344 saved loop views (runs/sort*/*/frames), in the Studio venv the loop uses: 0 verdict flips vs CPU (56 bad views), max |score diff| 0.0012, 44-47 ms/view vs 58-62 ms CPU. MVP inspector unchanged. Not yet run on the arm.
- 2026-12-06 ~12:40: v5 detector device matrix saved (docs/efficiency_20261205/DETECTOR_V5_NPU.md + detector_v5_npu/results.json + check_flips.py). All 344 loop views vs full CPU: whole model on NPU 276 flips (80 %), max diff 0.883 -> unusable; NPU split 0 flips, 0.0012, 37-47 ms; GPU split 0 flips, 0.0018, 31 ms; CPU 48-62 ms. ./sort --detector-device NPU|GPU|CPU and --detector-cpu (in --help) -> sort_cycle --detector-device; v5 only, the MVP detector ignores it. Branch worktree-v5-npu.
