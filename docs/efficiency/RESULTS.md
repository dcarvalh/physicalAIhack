# Efficiency results (2026-12-06 01:05)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power 9.38 W; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## SmolVLA policy, one 50-action chunk (inputs as in the loop: 2 × 1280×720 frames)

| Model | Weights | Device | p50 ms | p99 ms | net mJ/chunk | W | Size MB | Load s |
|---|---|---|---|---|---|---|---|---|
| smolvla_pick | fp16 | CPU | 1867.36 | 2334.04 | 33422.8 | 27.5 | 813.2 | 6.4 |
| smolvla_pick | fp16 | GPU | 64.27 | 67.0 | 1729.3 | 36.2 | 813.2 | 7.9 |
| smolvla_pick | openvino_int8 | CPU | 1871.92 | 2483.1 | 29140.6 | 24.2 | 462.6 | 7.1 |
| smolvla_pick | openvino_int8 | GPU | 55.43 | 57.33 | 1524.2 | 36.8 | 462.6 | 8.3 |
| smolvla_place | fp16 | CPU | 2023.02 | 2603.95 | 24529.1 | 21.3 | 812.9 | 6.8 |
| smolvla_place | fp16 | GPU | 65.23 | 66.27 | 1673.4 | 35.3 | 812.9 | 8.1 |
| smolvla_place | openvino_int8 | CPU | 1990.56 | 2611.72 | 29786.7 | 24.3 | 462.3 | 7.4 |
| smolvla_place | openvino_int8 | GPU | 55.14 | 57.13 | 1408.1 | 34.9 | 462.3 | 8.1 |

Before OpenVINO (5 Dec morning, PyTorch on XPU via run_policy.py): ~1000–2000 ms per chunk (docs/how-we-worked/notes/SORT_PLAN.md).

## PatchCore inspection, one view (1×3×256×256)

| Device | p50 ms | p99 ms | net mJ/view | W | Cold compile s |
|---|---|---|---|---|---|
| CPU | 42.9 | 73.1 | 1104.9 | 32.4 | 0.12 |
| GPU | 8.49 | 9.13 | 258.7 | 39.8 | 0.33 |
| NPU | 29.04 | 29.8 | 110.6 | 13.2 | 0.09 |

## Policy and PatchCore at the same time (GPU+NPU, the loop's device split)

30.1 s: policy p50 85.78 ms / p99 100.29 ms (364 chunks); PatchCore p50 68.82 ms / p99 77.01 ms (560 views); package 24.7 W (15.3 W above idle). Compare with the solo rows above.
