# Efficiency results (2026-12-06 04:58)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power –; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## Start-up: compile cold vs with the OpenVINO model cache (CACHE_DIR)

| Model | Device | IR MB | Cold s | Cached s | Faster |
|---|---|---|---|---|---|
| smolvla_pick | GPU | 793.6 | 7.3 | 0.27 | 27.0× |
| smolvla_place | GPU | 793.6 | 6.78 | 0.26 | 26.1× |
