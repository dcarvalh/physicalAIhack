# Efficiency results (2026-12-06 01:11)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power 8.45 W; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## Thermal soak, 600 s of policy chunk + 4 PatchCore views back to back

Average package 19.6 W (idle 8.5 W), max 84.0 °C (critical 100.0 °C, headroom 16.0 °C), 0 throttle events. CSV: `runs/bench/soak-1206-011204.csv`.

| Minute | policy p50 | policy p99 | PatchCore p50 | PatchCore p99 | °C | throttles |
|---|---|---|---|---|---|---|
| 1 | 72.01 | 86.78 | 29.32 | 58.78 | 59.0 | 0 |
| 2 | 70.2 | 87.63 | 29.73 | 57.54 | 59.0 | 0 |
| 3 | 72.99 | 88.04 | 29.71 | 58.68 | 60.0 | 0 |
| 4 | 72.57 | 90.32 | 29.63 | 58.56 | 64.0 | 0 |
| 5 | 73.25 | 90.61 | 30.14 | 57.6 | 84.0 | 0 |
| 6 | 74.39 | 91.6 | 33.36 | 58.78 | 58.0 | 0 |
| 7 | 72.48 | 90.09 | 30.34 | 55.55 | 63.0 | 0 |
| 8 | 75.97 | 89.22 | 30.59 | 57.75 | 68.0 | 0 |
| 9 | 73.53 | 95.59 | 31.59 | 60.0 | 58.0 | 0 |
| 10 | 72.85 | 88.99 | 29.68 | 58.78 | 69.0 | 0 |
