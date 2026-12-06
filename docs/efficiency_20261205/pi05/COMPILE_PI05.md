# Efficiency results (2026-12-06 04:57)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power –; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## Start-up: compile cold vs with the OpenVINO model cache (CACHE_DIR)

| Model | Device | IR MB | Cold s | Cached s | Faster |
|---|---|---|---|---|---|
| pi05_pick | GPU | 6488.8 | 18.11 | 1.94 | 9.3× |
| pi05_place | GPU | 6488.8 | 18.1 | 1.52 | 11.9× |
