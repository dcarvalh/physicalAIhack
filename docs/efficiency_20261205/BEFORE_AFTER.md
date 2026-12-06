# Before / after and slide numbers

## Pi0.5 (the demo policy), measured 6 Dec 04:37–06:00 on the robot laptop

Sources: `pi05/` (Phase A: RESULTS_PI05, SOAK_PI05, BENCHMARK_APP, COMPILE_*, CONDITIONS), `pi05_int8_accuracy/`,
`runs/` (Phase B arm runs, PHASE_B_NOTES). Studio's backend was running (it tracks the Modal pick training).

| What | Before | After | Gain |
|---|---|---|---|
| Pi0.5 chunk, CPU → iGPU (FP16) | 10,636 ms, 155 J | **183 ms, 5.6 J** | **58× faster, 28× less energy** |
| FP16 → INT8 weights (NNCF, iGPU) | 183 ms, 5.6 J, 6.5 GB | **142 ms, 4.4 J, 3.8 GB** | **22 % faster, 21 % less energy, 1.7× smaller**; accuracy pick 1.68 → 1.80 (+7 %, within sample noise), place 1.35 → 1.25 |
| Same on the arm (place, B1 → B3) | 229 ms per chunk | **184 ms** | 4/4 placed both ways |
| Sync → async + end-on-event (arm, place) | arm waits **215 ms** per chunk, place 6.0 s | **0 ms**, place **3.5 s** | **−42 % place time**, 0 late ticks, 4/4 placed |
| Start-up: compile cold → OpenVINO model cache | Pi0.5 18.1 s (SmolVLA 7.3 s) | **1.5–1.9 s** (SmolVLA 0.27 s) | **9–12×** (SmolVLA 26×) |
| PatchCore view, CPU → NPU | 40.9 ms, 1,409 mJ | **29.2 ms, 155 mJ** | **9× less energy** at 10.7 W; iGPU 8.3 ms but 292 mJ. benchmark_app confirms: CPU 64.7 / GPU 12.5 / NPU 28.9 ms median |

**Thermal and power (Pi0.5):** 10-min soak (policy + 4 views back to back): 19.3 W average (idle 4.6 W), **max 57 °C,
43 °C headroom, 0 throttle events**, policy p50 191–217 ms. Real arm runs: whole-package **~9–11 W average,
610–660 J per brick** (incl. human hand-in time). Brief package spikes to 88–93 °C during arm runs; the package
throttle counter rose by 8 in run B3 (0 in B1, B2), so say "no sustained throttling", not "never throttles".

**Both models at once (stress test):** policy 281 ms, PatchCore 38 ms, 25.7 W. In the loop they take turns.

**Inference share:** 1.5–2.8 % of a hand-fed cycle (compute 1.1–1.7 s of ~57–60 s).

**PatchCore in the loop:** ~60 ms per view vs 29 ms on the NPU alone; ~30 ms is Python crop/mask/pre-processing,
first view 112–132 ms. Next optimisation (pre-processing into the OpenVINO graph).

### Slide lines (Pi0.5)
1. Pi0.5 on the iGPU: **183 ms per 50-action chunk, 58× faster and 28× less energy than CPU**.
2. NNCF INT8 weights: **22 % faster, 1.7× smaller, same accuracy**, 4/4 places on the arm.
3. Predicting the next chunk while the arm moves: **arm wait 215 → 0 ms, place 6.0 → 3.5 s**.
4. Inspection on the NPU: **9× less energy than CPU**. 10 min full load: **0 throttling, 43 °C headroom**.
5. OpenVINO model cache: **start-up 18 s → 2 s**.

---

# SmolVLA (MVP policy), robot laptop, 6 Dec 01:05–01:22

Source: RESULTS.md, SOAK.md, NOTES.md in this folder (`src/metrics/bench_models.py`, Core Ultra X9 388H, OpenVINO
2026.5, balanced profile, AC, laptop idle, Studio stopped). Energy = RAPL package, net of idle (8.5–9.4 W).
Dashboard: http://localhost:8765/efficiency reads the same files.

## Before / after

| What | Before | After | Gain |
|---|---|---|---|
| SmolVLA pick, one 50-action chunk | 1,867 ms, 33.4 J (OpenVINO FP16 on CPU) | **64 ms, 1.73 J** (iGPU FP16, deployed) | **29× faster, 19× less energy** |
| … with INT8 weights (NNCF, Studio's own hook) | 64 ms, 1.73 J, 813 MB (iGPU FP16) | **55 ms, 1.52 J, 463 MB** (iGPU INT8) | 14 % faster, 12 % less energy, 1.8× smaller; accuracy = FP16 (pick 2.17 vs 2.17, place 3.18 vs 3.22) |
| SmolVLA place chunk | 2,023 ms, 24.5 J (CPU FP16) | 65 ms / 55 ms (iGPU FP16 / INT8) | 31× / 37× faster |
| PatchCore, one inspection view | 42.9 ms, 1,105 mJ (CPU) | **29.0 ms, 111 mJ** (NPU) | **10× less energy**, 13 W vs 32 W. iGPU is fastest (8.5 ms) but 2.3× the NPU's energy and is the policy's engine |
| Earlier policy path (not re-measured) | PyTorch on XPU, ~1–2 s per chunk, arm paused | OpenVINO iGPU, 64 ms | quote only as "about 20×" or leave out |

## Thermal headroom and power

- 10 min of policy chunk + 4 PatchCore views back to back (far above the loop's real duty cycle): average **19.6 W**
  (idle 8.5 W), max **84 °C of 100 °C critical (16 °C headroom)**, **0 throttle events**, policy p50 flat 70–76 ms.
- Inference is **5 %** of a sort cycle (3.9 s of 71 s per brick, MVP run); the rest is arm motion.
- Both models flat out at once: policy 86 ms, PatchCore 69 ms, 24.7 W. They share memory bandwidth and CPU
  pre-processing; in the loop they take turns, so each runs at solo speed.

## Slide lines (4)

1. Policy on the iGPU: **64 ms per 50-action chunk, 29× faster and 19× less energy than CPU**.
2. Inspection on the NPU: **29 ms, 111 mJ per view, 10× less energy than CPU**, leaving the iGPU to the policy.
3. INT8 weights via NNCF: **1.8× smaller, 14 % faster, same accuracy**; we kept FP16 on the arm because the gain is small and FP16 is what we validated.
4. **10 minutes at full load: 0 throttling, 16 °C headroom**; inference is only 5 % of each cycle, so the arm, not the chips, sets the pace.

## Still missing (SmolVLA section; see Pi0.5 above for what's done)

- **Energy per sorted brick** (J and Wh per 1,000): needs a `sort_master --real` run after the 22:30 pull (it logs
  `runs/telemetry-*.csv` on its own); copy that CSV + the run's `cycles.jsonl` here. The dashboard then shows it live.
- Arm runs: `--end-on-event`, `--async-chunks` A/B, robustness (6 bricks, 2 with clutter), backup video.
- Pi0.5 (run at 00:37, places ~2× faster than SmolVLA) was not benchmarked; add `--pick-model/--place-model` for it if it becomes the demo policy.
