# Multi-brick pick recording: handoff (6 Dec 2026)

Goal: more pick demos with **several bricks on the table**, merged with the old pick data, to train a new Pi0.5
pick that is more robust. **The MVP and its data are never touched**: the old recordings (`~/vla-recordings/pick`,
`pick_2cam`), the Studio datasets and the models stay as they are. Everything new gets a new name.

## What was added (branch `worktree-brick-layout`, not merged to main)

- `src/vla/brick_layout.py`: random, balanced layouts. 1-5 bricks per layout, each in a different cell of the
  recorder's 4x4 grid (`GRID_XY`), random spot, rotation, colour, ~15 % touching. Least-used cells first
  (counts in `runs/brick_layout/counts.json`), so coverage stays even (40 simulated layouts: 7-8 per cell).
  No human choice of positions = no bias.
- `src/vla/record_pick.py --pick-only --layout`: waits at the start pose (leader locked) with the layout drawn
  **live** on the overhead view; next brick = green outline, picked = grey. space = GO. New layout when all
  are picked. Each kept episode's layout + brick go to `~/vla-recordings/<name>_layouts.jsonl`.
- Found: plain `--pick-only` (without `--layout`) starts recording right after the reset, with no WAIT, so
  episodes ran into the 45 s limit. Use `--layout`.

## Pick rule (Peter's decision)

Always pick the brick **closest to the robot base** (the layout numbers them in that order, 1 = closest).
Same task text as before: `"pick up a brick"`. Same start pose (`poses.json` `start`, unchanged since the old
53 episodes), same end: brick lifted ~5 cm and held still.

## Setup (gotchas found)

- Python: the **Studio venv** (`~/physical-ai-studio/application/backend/.venv/bin/python`). lerobot312 has no
  `datasets`, `lerobot` env has no `cv2`.
- OpenCV window needs `QT_QPA_PLATFORM_PLUGIN_PATH=<venv>/lib/python3.13/site-packages/cv2/qt/plugins`.
- Camera check: overhead PASS; side camera moved ~35 px (inspection only, not in the pick training set), so
  run with `--skip-camera-check`. Do NOT re-save the reference (MVP inspection uses it).
- Studio backend can stay running, but don't open teleop/recording in Studio (it swapped the arms last time).

## Record

```bash
cd ~/physicalAIhack/.claude/worktrees/brick-layout     # or main, once merged
V=~/physical-ai-studio/application/backend/.venv
QT_QPA_PLATFORM_PLUGIN_PATH=$V/lib/python3.13/site-packages/cv2/qt/plugins \
  $V/bin/python -I src/vla/record_pick.py --pick-only --layout --name pick_v3 --skip-camera-check
```

Per episode: put the bricks in the outlines → hold the leader → **space** → pick the green one, lift, hold
still (ends + keeps by itself) → put the brick off the table, open the gripper → next. Don't reset between
bricks; new layout only when the table is empty. Keep each pick under 45 s.

Keys (--layout): space = GO / continue, d (or Backspace or r) = REDO this brick (works while recording and for 3 s
after DONE; then it is kept), k = keep now (good pick but no DONE), q = quit (parks the
leader first), g = go anyway after a camera-check fail.

Test run: `~/vla-recordings/pick_test` (throwaway, 2+ episodes of ~12 s at 29 Hz). Real data: `pick_v3`.
Target: about as many multi-brick episodes as the old single-brick ones (50+).

## After recording

1. Check: start poses vs the old episodes, lengths, both videos, task text.
2. Build `pick_v3` EXACTLY like the old `pick_2cam` was built (NOT prepare_dataset.py: the old data was never
   trimmed; see `docs/STUDIO_TRAINING_HANDOFF.md`), then merge into a NEW dataset (sources are only read):
   ```bash
   $PY -I src/vla/downscale_dataset.py ~/vla-recordings/pick_v3 ~/vla-recordings/pick_v3_360p
   $PY -I src/vla/drop_cameras.py ~/vla-recordings/pick_v3_360p ~/vla-recordings/pick_v3_2cam "table side camera"
   # merge pick_2cam + pick_v3_2cam -> pick_2cam_v2 with LeRobot's merge (lerobot-edit-dataset, merge
   # operation / lerobot.datasets.dataset_tools.merge_datasets); check features + fps match first
   ```
   No trimming, so start moving right after GO (new test episodes: 11.5 s median vs 6.7 s old).
3. Import into Studio EWBN #3, train Pi0.5 like `pi05_pick_2cam_v1` as `pi05_pick_2cam_v2`. Studio's download
   fails on disk quota (STUDIO_BUGS #4): fetch `artifact.zip` from the Modal volume.
