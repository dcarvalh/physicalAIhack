# Before / after and slide numbers (robot laptop, 6 Dec 01:05–01:22)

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

## Still missing

- **Energy per sorted brick** (J and Wh per 1,000): needs a `sort_master --real` run after the 22:30 pull (it logs
  `runs/telemetry-*.csv` on its own); copy that CSV + the run's `cycles.jsonl` here. The dashboard then shows it live.
- Arm runs: `--end-on-event`, `--async-chunks` A/B, robustness (6 bricks, 2 with clutter), backup video.
- Pi0.5 (run at 00:37, places ~2× faster than SmolVLA) was not benchmarked; add `--pick-model/--place-model` for it if it becomes the demo policy.
