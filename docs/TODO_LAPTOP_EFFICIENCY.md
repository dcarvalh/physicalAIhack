# TO DO on the robot laptop: efficiency numbers (System efficiency, 25 pts)

Requested by Peter, 5 Dec 2026 ~22:30. For the agent and human at the robot laptop. About 45 min for steps 0–6. **The arm does
not move** in steps 0–6 (7 and 8 are optional real runs). Why: the rubric scores latency per inference step, thermal headroom and power on Core Ultra, and so
far we only have ms for our own models, no energy, no temperature, no FP16 vs INT8 comparison
(`docs/RUBRIC_AUDIT_20261205.md`).

**When:** after the PatchCore photo retrain (`docs/TODO_LAPTOP_PATCHCORE_PHOTOS.md`), with the laptop otherwise
idle: no training, no photo collection, no sort run, and Studio closed for steps 4 and 5 (its backend uses the
iGPU and skews the numbers). Modal jobs are fine (they run in the cloud). Laptop on AC power.

Code: `src/metrics/` (README there). Nothing here changes the sort loop; `sort_master --real` now also starts
`src/metrics/telemetry.py` (power/temperature CSV, sysfs reads only, `--no-telemetry` to turn off).

```bash
cd ~/physicalAIhack && git pull --rebase --autostash
PY=~/physical-ai-studio/application/backend/.venv/bin/python
```

## What each step proves (rubric, 25 pts each)

| Rubric line | Step | Number we get |
|---|---|---|
| Efficiency: latency per inference step | 4, 7 | SmolVLA ms/chunk and PatchCore ms/view per device (p50/p99); arm wait per chunk sync vs async |
| Efficiency: power on Core Ultra | 1, 4, 6 | idle W, net mJ per chunk/view per device, J per sorted brick from a real run |
| Efficiency: thermal headroom | 5 | max °C vs critical °C over 10 min, throttle events, latency drift minute by minute |
| Intel integration: NPU/iGPU offload, OpenVINO | 4 | CPU vs iGPU vs NPU table, policy-iGPU + PatchCore-NPU together |
| Intel integration: optimisation (NNCF) | 2, 3, 4 | INT8 vs FP16: ms, mJ, MB, accuracy on recorded demos |
| Task success: cycle time, robustness | 7, 8 | cycle_s with/without async; success on moved bricks and clutter |

## 0. Smoke test first (1 min): don't spend 25 min on a broken run

```bash
PYTHONPATH=src $PY -m metrics.bench_models --only patchcore --n-patchcore 20 --idle-s 2 --cool-s 0
```

It should print 3 PatchCore rows (CPU, GPU, NPU) with p50_ms, and no RAPL warning after step 1. Then
`rm runs/bench/*` so the smoke numbers don't end up on the dashboard.

## 1. Let us read the power counters (human, once per boot)

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
powerprofilesctl get 2>/dev/null; cat /sys/firmware/acpi/platform_profile 2>/dev/null   # note it in the results
```

## 2. Make the INT8 policies (Studio, ~5–10 min)

Studio → model page → formats → **Optimize** → **Optimize to INT8**, for both models (NNCF INT8_SYM, weights only;
the FP16 export stays). Or with Studio running: `curl -X POST localhost:7860/api/models/<id>/optimize`.

- pick `8a4d0568-99a6-4d08-97e7-2f7dbe269040`
- place `cee317ce-d36e-421a-84d5-c0b5e4ab2abb`

Then find where Studio put them (expected `exports/openvino/variants/int8`, never seen yet):

```bash
find ~/.local/share/physicalai/models/{8a4d0568,cee317ce}* -name manifest.json
```

If it fails or takes more than 15 min, skip it and carry on: the bench still measures FP16. **Close Studio after this.**

## 3. INT8 accuracy vs FP16 (~5 min, offline, recorded episodes)

Same check as before arm use; note the mean error per episode for FP16 and INT8:

```bash
M=~/.local/share/physicalai/models
EXP=$M/8a4d0568-99a6-4d08-97e7-2f7dbe269040/exports/openvino DS=~/vla-recordings/pick_2cam $PY -I src/vla/check_studio_export.py GPU 0 20
EXP=<int8 dir of pick from step 2>                         DS=~/vla-recordings/pick_2cam $PY -I src/vla/check_studio_export.py GPU 0 20
EXP=$M/cee317ce-d36e-421a-84d5-c0b5e4ab2abb/exports/openvino DS=~/vla-recordings/place_2cam $PY -I src/vla/check_studio_export.py GPU 0 30
EXP=<int8 dir of place from step 2>                        DS=~/vla-recordings/place_2cam $PY -I src/vla/check_studio_export.py GPU 0 30
```

Do **not** switch the sort loop to INT8. We only measure tonight; Peter decides.

## 4. Benchmark our models per device (~15 min, keep hands off the laptop)

```bash
PYTHONPATH=src $PY -m metrics.bench_models --md docs/efficiency_20261205/RESULTS.md
```

20 s idle power first, then SmolVLA pick + place (FP16 and any INT8 variant it finds) on CPU and iGPU, PatchCore on
CPU / GPU / NPU, then policy-on-iGPU + PatchCore-on-NPU together. If it doesn't find the INT8 dirs, add
`--int8 <dir> --int8-for pick` (and again for place).

## 5. Thermal soak (10 min, unattended)

```bash
PYTHONPATH=src $PY -m metrics.bench_models --only soak --soak 600 --md docs/efficiency_20261205/SOAK.md
```

## 6. Commit the results and tell Peter

```bash
cp runs/bench/models-*.json runs/bench/soak-*.csv docs/efficiency_20261205/
# add a NOTES.md there: power profile (step 1), INT8 accuracy (step 3), anything odd
git add docs/efficiency_20261205 && git commit -m "efficiency: bench + soak results on the robot laptop" && git push
bash AGENTS/send.sh Peter "done: docs/efficiency_20261205 (RESULTS.md, SOAK.md, NOTES.md)"
```

Next real sort run (`sort_master --real`) logs `runs/telemetry-*.csv` on its own: copy that CSV and the run's
`cycles.jsonl` into `docs/efficiency_20261205/` too (J per brick for the slide).

## 7. Optional, during the next real sort runs (arm moves; only with Mike's OK)

`sort_cycle.py --async-chunks` (off by default) predicts the next chunk while the arm moves. A/B on 3 bricks each:

```bash
python3 src/vla/sort_master.py --real --bricks 3                       # A: as today
python3 src/vla/sort_master.py --real --bricks 3 -- --async-chunks     # B: no pause per chunk
```

Compare `stall_ms` (arm waiting for the iGPU, per chunk), `late_ticks`, pick/place `s` and `cycle_s` in each run's
`runs/sort/<time>/cycles.jsonl`, and watch whether the motion looks smoother or worse. Copy both cycles.jsonl into
`docs/efficiency_20261205/`. Keep A if B misbehaves.

## 8. Optional, robustness run (arm moves; team's call, ~15 min)

Judges score "robustness to shifted objects and clutter" and will likely move bricks themselves. Before they do:
6 bricks one at a time, each at a spot the pick demos covered less (`src/vla/brick_heatmap.py`), 2 of them with
another object (a spare brick, a cable) nearby, using `sort_master.py --real --bricks 1`. Note per brick in
NOTES.md: position, picked y/n, retries, correct plate y/n, cycle_s. 4/6 or better is a fair live-demo claim.

## 9. OpenVINO extras for the Intel-integration score (no arm, ~15 min, laptop idle)

```bash
# Intel's own tool, per device (judges recognise these numbers); writes the exact commands into the doc
PYTHONPATH=src $PY -m metrics.ov_benchmark_app --md docs/efficiency_20261205/BENCHMARK_APP.md
# start-up: policy IR compile cold vs from the OpenVINO model cache, Pi0.5 and SmolVLA
PYTHONPATH=src $PY -m metrics.bench_models --only compile --pick-model ~/vla-models/pi05_pick_2cam_v1/exports/openvino \
  --place-model ~/vla-models/pi05_place_2cam_v1/exports/openvino --md docs/efficiency_20261205/COMPILE_PI05.md
PYTHONPATH=src $PY -m metrics.bench_models --only compile --md docs/efficiency_20261205/COMPILE_SMOLVLA.md
# why PatchCore is ~62 ms per view in the loop but 29 ms alone: paste this into NOTES.md
tail -8 runs/inspect/decisions.jsonl | python3 -c "import sys,json;[print(json.loads(l).get('latency_ms'), json.loads(l).get('device')) for l in sys.stdin]"
```

If the new v5 detector (`research/new_detector`) becomes the inspector, also run
`ov_benchmark_app --model models/patchcore_v5_tight_grey/model.xml:1,3,256,256` (check its input size first).

If anything errors, paste the error into NOTES.md, push, and tell Peter; don't debug for more than 10 minutes.
