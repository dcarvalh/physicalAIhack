# Rubric audit, 5 Dec 22:15 (efficiency first)

Peter asked for an honest audit of the four 25-point categories against what `main` (de157d4) has, with ranked tasks doable before Sun 14:00. Scores are estimates, not judge data.

## Scores now

| Category | Est. now | Est. after top tasks | Main gap |
|---|---|---|---|
| Task success | 12/25 | 15 | One clean 3/3 run (`docs/MVP_20261205.md`); earlier runs 3/4. Cycle 50–93 s. Robustness to moved bricks and clutter never tested. Pick misses, judge timeouts (SORT_PLAN 2–4). |
| Intel tech integration | 18/25 | 20 | Strong: SmolVLA on iGPU via OpenVINO, PatchCore on NPU, Kokoro TTS on OpenVINO, Studio → Modal → OpenVINO export. Robotics AI Suite: Peter said it was used for station calibration, but the repo calibration is our own ChArUco + MuJoCo scripts; confirm which Suite component before claiming it. Missing: NNCF/INT8 not used, device choice not backed by our own models' per-device numbers. |
| System efficiency | 8/25 | 17–19 | Only ResNet-50 has ms + mJ per device. Our own models have latency only. No power or temperature from a real run, no thermal soak, no before/after table, inference is synchronous (arm stalls ~105 ms every chunk). |
| Creativity & presentation | 17/25 | 19 | Live dashboard + 3D twin, voice narrator, judge-marks-a-brick moment, slides. Efficiency slide still has XX placeholders. |

## What efficiency evidence exists today

- Policy (SmolVLA, OV FP16, iGPU): 62 ms/chunk offline, 104–110 ms inside the loop (`cycles.jsonl`). Before OpenVINO: PyTorch on XPU 1–2 s/chunk (SORT_PLAN 11:30) → a ~10–20× story, never measured cleanly side by side.
- PatchCore (NPU): ~62 ms/view in the loop, 30 ms offline; first view 138–149 ms (no warm-up).
- ResNet-50 bench only: CPU 11.3 ms / 419 mJ, GPU 0.97 ms / 29 mJ, NPU 1.29 ms / 16.5 mJ.
- Dashboard already computes J per brick and shows package power + temp **if** `runs/telemetry-*.csv` exists, and a per-device table **if** `runs/bench/bench-*.json` exists. Neither is produced by the loop: `telemetry.py` and `bench.py` live only in `~/openvino-tools` on the laptop, not in the repo, and `sort_master.py` doesn't start telemetry.
- Compute is a small share of the cycle: over the 3 MVP bricks, inference is 3.9 s of a 71 s average cycle (5 %; brick 1 alone 5.4 s of 70.7 s). The rest is motion, judge stillness waits and scripted moves. Say this in the pitch: it shows we know where time goes.

## Ranked tasks (points ÷ hours)

| # | Task | Pts | Hours | Who / machine | Notes |
|---|---|---|---|---|---|
| 1 | **Live telemetry in every run.** Copy `telemetry.py` + `bench.py` into `src/metrics/`; `sort_master --real` starts telemetry (1 Hz RAPL package/psys W, temp, NPU/iGPU busy, throttle count) → `runs/telemetry-*.csv`; dashboard already shows W, °C and J/brick. | +4 eff | 1 | Peter's agent writes it (cloud), 10 min test on laptop | Needs `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj` once per boot. Add it to sort_master's checks. |
| 2 | **Before/after table on our real models.** One script: SmolVLA chunk on PyTorch CPU / PyTorch XPU / OV CPU / OV iGPU FP16 / OV iGPU INT8; PatchCore on CPU / GPU / NPU. p50, p99, net mJ (idle-subtracted RAPL). Writes `runs/bench/*.json` (dashboard reads it) + a markdown table for the slide. | +4 eff, +1 Intel | 1.5 | Peter's agent writes, laptop runs it offline with the arm idle (~20 min) | Run it when the arm isn't, or numbers get skewed. |
| 3 | **Async chunk prefetch** in `run_model` (`sort_cycle.py`): start the next chunk on a worker thread ~4 ticks before the current one runs out, using the latest obs. Report "arm stall per chunk": ~105 ms → ~0 ms, plus smoother motion. | +2 eff, +1 task | 1.5 | Mike's file: message Mike first; test 3 bricks on the arm | Keep a `--sync` flag to fall back. `async_policy.py` in project files is a starting point. |
| 4 | **INT8 weight-only SmolVLA** (Studio model page → Optimize to INT8, NNCF INT8_SYM). Compare to FP16 with `check_studio_export.py` (chunk error) and #2 (ms, mJ, MB). Use on the arm only if chunk error ≈ FP16 and 3/3 picks work. | +2 eff, +1 Intel | 1.5 | Laptop (Studio) | Even if we keep FP16, "we measured INT8: X ms faster but Y more error, so we kept FP16" scores with Intel engineers. |
| 5 | **10-minute thermal soak**: loop (or bench loop of policy + PatchCore) for 10 min with telemetry; show steady p99, max temp, 0 throttle events. One chart. | +2 eff | 0.5 | Laptop, unattended | Do it overnight-safe in bench mode, no arm needed. |
| 6 | **Efficiency slide + dashboard line**: per sorted brick = compute ms, J, % of cycle that is compute; NPU vs GPU vs CPU J/inspection; before/after table. Fill the XX in the Canva deck. | +2 eff, +1 pres | 0.5 | Peter | After 1, 2, 5. |
| 7 | Small fixes: PatchCore warm-up inference at load (first view 140 → 62 ms); find why loop latency (105 ms) is above offline (62 ms): likely 2 × 720p frames copied to iGPU per chunk + CPU contention; try passing pre-resized frames. | +1 eff | 0.5–1 | Peter's agent + laptop | Low risk. |
| 8 | Cycle time: SORT_PLAN 3 (end pick/place on "lifted"/"released" instead of 1 s stillness) and 2 (empty-table check). | +2 task | 1–2 | Mike / David | Biggest cycle-time win; not efficiency but same metric family. |
| 9 | Robustness run: 5–8 bricks at new positions + one with clutter, report x/y. | +2 task | 1 | Arm, Sat night or Sun morning | Judges test this live anyway; better to know first. |
| 10 | Robotics AI Suite: claim it only after confirming which component was used. | +0.5 Intel | 0.1 | Peter | Don't build more for it. |

**Suggested order tonight:** 1 and 2 in parallel (code from the cloud, no arm), 4 starts on the laptop while 2 is written, 3 only if Mike agrees before freeze, 5 runs unattended after freeze, 6 Sunday morning. Total for efficiency items ≈ 6 h of work spread over people; ~+10 points if 1–6 land.

## Not worth it

- Policy on the NPU: SmolVLA's dynamic text/VLM parts won't compile static on the NPU in time; iGPU is the right answer, say why.
- Full INT8 (activations) on the policy: known joint drift (CheckurAI, 27–38°).
- INT8 PatchCore: shifts thresholds, ~no NPU gain.

## Re-review, 5 Dec 22:50 (after tonight's code)

Code for efficiency items 1–7 is on main (src/metrics, dashboard panel, PatchCore warm-up, `--async-chunks`); the
numbers only exist once the robot laptop runs `docs/TODO_LAPTOP_EFFICIENCY.md` (steps 0–6, ~45 min, arm idle).

| Category | Now | If the laptop run lands | Still missing after that |
|---|---|---|---|
| Task success | 12 | 12–13 (async: smoother, ~0.4 s per phase) | **Now the weakest.** Judge stillness timeouts (SORT_PLAN 3), empty-table search (SORT_PLAN 2), pick misses, robustness never measured (TODO step 8). |
| Intel integration | 18 | 20 | Robotics AI Suite only if confirmed. |
| System efficiency | 8 | 17–19 | A real-run J per brick (next `sort_master --real` logs it automatically). |
| Creativity & presentation | 17 | 18–19 | Efficiency slide with real numbers; product-thinking numbers (bricks per hour, Wh per 1,000 bricks, from cycle_s and J per brick). |

**Recommendation:** once the laptop run is queued, the next points are in task success. Mike/David: SORT_PLAN 3
(end pick/place on "lifted"/"released" instead of 1 s stillness) cuts the cycle and removes the timeouts the
judges would see; then TODO step 8 so we know our robustness before the judges move bricks.

## Points plan, 6 Dec 04:15 (efficiency + Intel integration; sub-weights are ours, not the rubric's)

| Efficiency part | Now | Max | How |
|---|---|---|---|
| Latency per step (9) | 5 | 9 | Pi0.5 bench, async A/B (Pi0.5 ~240 ms wait → ~0), PatchCore 62→29 ms, compile cache |
| Thermal headroom (6) | 4 | 6 | Pi0.5 soak, live °C during demo |
| Power (7) | 3 | 7 | J per brick (real run), Pi0.5 INT8 energy, Wh per 1,000 |
| Evidence (3) | 2.5 | 3 | benchmark_app commands |
| **Total** | **~15** | **~22 realistic** | |

| Intel part | Now | Max | How |
|---|---|---|---|
| OpenVINO everywhere (8) | 7 | 8 | Pi0.5 numbers |
| NPU/iGPU offload (8) | 6 | 8 | Pi0.5 per device, live terminal CPU/GPU/NPU run |
| Optimisation tools (5) | 2.5 | 5 | Pi0.5 INT8, deploy INT8 if accurate, benchmark_app, cache |
| Toolchain (4) | 3 | 4 | Robotics AI Suite only if the component is confirmed |
| **Total** | **~18.5** | **~23** | |

Order: Pi0.5 INT8+bench+soak (40 min, +5.5), real runs async + telemetry (30 min, +4.5), step 9 (15 min, +1.5).
