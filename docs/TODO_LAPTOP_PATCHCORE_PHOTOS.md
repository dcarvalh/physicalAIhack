# TO DO on the robot laptop: more PatchCore photos at the 4 run angles

Requested by Peter, 5 Dec 2026 ~21:45. For the agent and human at the robot laptop. About 45 min, arm needed.

**Why:** `sort_cycle.py` inspects at 4 wrist angles (wrist_roll -98 / -33 / +33 / +98). The current PatchCore was
trained on ~300 photos from 12-angle sweeps (`collect_sweep` default), and only 2 of the 12 angles match the
run angles exactly. We want lots of photos at exactly the 4 angles, then check their quality before training.
Same collector as before, so the data stays consistent (same pose, sag fix, camera lock, crop). Only the
number of views changes. The recorded pick/place demos are all at one other angle (-52.6): optional extra only, see below.

**Old + new data are combined:** collect_sweep adds the new photos to `data/raw/` next to the ~300 old ones, and
`vision.prepare` trains on all of them. Do not delete or move `data/raw/`. Optional extra: the recorded
pick_inspect views (`vision.from_recordings`, then `cp data/raw_rec/good/* data/raw/good/`) are one more angle
(-52.6) for the shared model.

Run every command from the repo root. Close any Studio session first (it holds the arm and the cameras).

```bash
git pull --rebase --autostash
PY=~/physical-ai-studio/application/backend/.venv/bin/python
cp -r models/patchcore models/patchcore_backup_$(date +%H%M)     # keep the current model
```

## 1. Collect (arm moves; human hands bricks in)

```bash
PYTHONPATH=src $PY -m vision.collect_sweep --label good   --views 4   # every good brick, 4 grips each
PYTHONPATH=src $PY -m vision.collect_sweep --label marked --views 4   # every defect brick, 4 grips each
PYTHONPATH=src $PY -m vision.collect_sweep --label empty  --views 4   # 3 rounds, gripper empty
```

- Each round takes 4 photos (~10 s). Then re-grip the same brick turned 90 deg and press Enter again: 4 grips per
  brick cover the faces the fingers hide.
- Target: all ~14 good bricks x 4 grips = ~220 good photos (~55 per angle), every colour and shape.
  Marked: ~20 grips with the mark facing out in different directions. Empty: 3 rounds.
- Same light as at run time: no extra lamps, nobody standing between the light and the brick.

## 2. Check quality (read only)

```bash
PYTHONPATH=src python3 -m vision.qc_photos                 # -> data/raw/qc/report.md + sheet_<angle>.jpg
```

Open `data/raw/qc/report.md` and the contact sheets (flagged photos have a red border). Flags: no brick / brick cut
by crop, blurry, lighting changed, brick hidden by the fingers, arm off the pose, duplicates, brick in an empty
photo. If they're real faults, move them out (the move can be undone) and re-collect what's missing:

```bash
PYTHONPATH=src python3 -m vision.qc_photos --move-bad      # -> data/raw_rejected/
```

Pass bar: >= 30 good per angle, every colour present at every angle, >= 20 marked, no "lighting" flags on new photos.

## 3. Train, calibrate, check (as in src/vision/README.md)

```bash
PYTHONPATH=src python3 -m vision.prepare
PYTHONPATH=src ~/anomalib-env/bin/python -m vision.train_patchcore --ratio 0.01
PYTHONPATH=src python3 -m vision.calibrate
PYTHONPATH=src python3 -m vision.bench_inspect
```

Then a dry sort run (`python3 src/vla/sort_master.py`) and a few real bricks with `--real --hand-pick`.
If the new model is worse on the held-out photos, restore `models/patchcore_backup_*`.

## 4. Report back

Send to Peter (`bash AGENTS/send.sh Peter "..."`): photo counts per angle from the QC report, flags, the new
threshold and held-out good max / marked min from calibrate, and the NPU latency.
