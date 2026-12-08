# Efficiency results (2026-12-06 04:37)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power 5.39 W; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## VLA policy, one 50-action chunk (inputs as in the loop: 2 × 1280×720 frames)

| Model | Weights | Device | p50 ms | p99 ms | net mJ/chunk | W | Size MB | Load s |
|---|---|---|---|---|---|---|---|---|
| pi05_pick | fp16 | CPU | 10636.46 | 10972.16 | 155200.7 | 20.0 | 6523.8 | 9.9 |
| pi05_pick | fp16 | GPU | 183.46 | 191.58 | 5623.5 | 35.9 | 6523.8 | 17.6 |
| pi05_pick | openvino_int8 | CPU | error: Exception from src/inference/src/cpp/core.cpp:117: | | | | 3810.3 | |
| pi05_pick | openvino_int8 | GPU | 142.31 | 147.47 | 4449.4 | 36.6 | 3810.3 | 17.9 |
| pi05_place | fp16 | CPU | 10681.42 | 11605.57 | 157530.0 | 20.0 | 6523.8 | 10.6 |
| pi05_place | fp16 | GPU | 193.89 | 210.0 | 6185.8 | 37.0 | 6523.8 | 17.8 |
| pi05_place | openvino_int8 | CPU | error: Exception from src/inference/src/cpp/core.cpp:117: | | | | 3810.3 | |
| pi05_place | openvino_int8 | GPU | 148.86 | 156.43 | 4672.5 | 36.7 | 3810.3 | 18.0 |

Before OpenVINO (5 Dec morning, PyTorch on XPU via run_policy.py): ~1000–2000 ms per chunk (docs/how-we-worked/notes/SORT_PLAN.md).

## PatchCore inspection, one view (1×3×256×256)

| Device | p50 ms | p99 ms | net mJ/view | W | Cold compile s |
|---|---|---|---|---|---|
| CPU | 40.91 | 45.24 | 1409.1 | 39.8 | 0.14 |
| GPU | 8.27 | 10.85 | 292.0 | 39.9 | 0.4 |
| NPU | 29.15 | 29.95 | 155.3 | 10.7 | 0.07 |

## Policy and PatchCore at the same time (GPU+NPU, the loop's device split)

30.2 s: policy p50 281.4 ms / p99 304.65 ms (120 chunks); PatchCore p50 37.95 ms / p99 85.61 ms (547 views); package 25.7 W (20.3 W above idle). Compare with the solo rows above.
