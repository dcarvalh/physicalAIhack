# Plan: optimise everything except the pick while the new pick model trains

Peter, 6 Dec ~04:20. The new pick model trains on Modal (cloud), so the robot laptop's iGPU/NPU and the arm are
free. Everything below either doesn't need a pick model, or uses the current Pi0.5 pick as a stand-in: a retrained
model of the **same architecture has the same latency, energy, size and INT8 speed-up**; only its accuracy and the
task numbers (pick success, cycle time) need the new model.
Points: our split in `docs/RUBRIC_AUDIT_20261205.md` (efficiency ~15 → ~22, Intel ~18.5 → ~23).

`PY=~/physical-ai-studio/application/backend/.venv/bin/python`, `P5=~/vla-models`, run from `~/physicalAIhack` after
`git pull --rebase --autostash`. Results → `docs/efficiency_20261205/`, commit + `send.sh Peter` after each phase.

## Phase A: no arm, laptop idle, Studio stopped (~75 min) — +7 pts

| # | Do | Command / where | Done when | Pts |
|---|---|---|---|---|
| A1 | INT8 copies of Pi0.5 pick + place | NNCF hook as for SmolVLA (`compress_weights_openvino_int8_sym`) → `~/int8_variants/pi05_{pick,place}/openvino_int8` | ~3 GB each, loads on GPU | |
| A2 | INT8 vs FP16 accuracy | `check_studio_export.py GPU` with EXP=FP16 / INT8 dir, DS pick_2cam ep 0 20, place_2cam ep 0 30 → NOTES.md | 4 numbers in NOTES.md | +1.5 |
| A3 | Pi0.5 per device | `PYTHONPATH=src $PY -m metrics.bench_models --pick-model $P5/pi05_pick_2cam_v1/exports/openvino --place-model $P5/pi05_place_2cam_v1/exports/openvino --int8 pick=<A1 pick> --int8 place=<A1 place> --policy-devices CPU,GPU --n-policy 20 --md docs/efficiency_20261205/RESULTS_PI05.md` (if CPU rows take >15 min: `--policy-devices GPU`) | RESULTS_PI05.md | +3 |
| A4 | Pi0.5 thermal soak | same `--pick-model`, `--only soak --soak 600 --md docs/efficiency_20261205/SOAK_PI05.md` | SOAK_PI05.md | +1 |
| A5 | OpenVINO extras | TODO_LAPTOP_EFFICIENCY.md step 9 (benchmark_app, compile cold vs cached for Pi0.5 + SmolVLA) | BENCHMARK_APP.md, COMPILE_*.md | +1.5 |

## Phase B: arm, brick handed in (`--hand-pick`, no pick model needed) (~40 min) — +4 pts

Inspect + place + return run exactly as in the demo; the pick is replaced by handing the brick in. Telemetry is on
by default (`runs/telemetry-*.csv`), so every run gives J per brick and live °C.

| # | Do | Command | Look at | Pts |
|---|---|---|---|---|
| B1 | Baseline, Pi0.5 place, sync | `python3 src/vla/sort_master.py --real --hand-pick --bricks 4 -- --place-model $P5/pi05_place_2cam_v1/exports/openvino` | cycles.jsonl: place `s`, `stall_ms` (~230), `cycle_s` | +1 |
| B2 | Same + async + end-on-event | `... -- --place-model ... --async-chunks --async-lead 9 --end-on-event` | `stall_ms` → ~0, `late_ticks`, place `s`, motion smooth? | +2 |
| B3 | INT8 place on the arm (only if A2 error ≈ FP16) | B2 with `--place-model <A1 place>` | 4/4 placed, same plates | +0.5 |
| B4 | PatchCore latency breakdown | `tail -8 runs/inspect/decisions.jsonl` latency_ms → NOTES.md (loop 62 ms vs 29 ms alone) | where the 33 ms go | +0.5 |

Copy each run's `cycles.jsonl` and `runs/telemetry-*.csv` into `docs/efficiency_20261205/runs/<name>/`.
**Keep rules:** async stays on if `late_ticks` ≤ 2 per phase and motion looks no worse; INT8 stays on if A2 error is
within ~5 % of FP16 and B3 placed 4/4. Otherwise keep FP16 / sync and say why in the pitch (that's also a good answer).

## Phase C: cloud (Peter's agent), in parallel with A and B

- C1 If B4 shows CPU pre-processing: move resize + scaling into the PatchCore graph (OpenVINO PrePostProcessor), test offline, hand to the laptop.
- C2 Dashboard `/efficiency` + slide PNGs + BEFORE_AFTER.md refreshed with Pi0.5 as each phase lands.
- C3 Pitch numbers: one line per rubric item, from the measured files only.

## Phase D: when the new pick model lands (~45 min, arm) — task success

| # | Do | Pts |
|---|---|---|
| D1 | Offline check: `check_studio_export.py GPU` on 2 pick episodes; same architecture → no re-bench needed, else `bench_models --only policy --place-model /nonexistent` (pick only, 5 min) | |
| D2 | 3-brick full runs with the configuration kept in B (async / INT8 / end-on-event) | +1–2 task |
| D3 | Robustness: 6 bricks at new spots, 2 with clutter → x/6 in NOTES.md | +1–2 task |
| D4 | Backup video of one full good run (`docs/videos/`) | insurance |
| D5 | Freeze ~12:30: tag the commit, no model or flag changes after | |

## If time runs out

Do A3, A4, B1, B2 (≈1 h, ≈+7 of the +11). Skip A5, B3, B4, C1.
