# Efficiency results (2026-12-06 04:46)

Machine: Intel(R) Core(TM) Ultra X9 388H, OpenVINO 2026.5.0-23836-f36b4c17f38-releases/2026/5, devices ['CPU', 'GPU', 'NPU']. Idle package power 4.63 W; mJ below are net of idle. Made by `src/metrics/bench_models.py`.

## Thermal soak, 600 s of policy chunk + 4 PatchCore views back to back

Average package 19.3 W (idle 4.6 W), max 57.0 °C (critical 100.0 °C, headroom 43.0 °C), 0 throttle events. CSV: `runs/bench/soak-1206-044634.csv`.

| Minute | policy p50 | policy p99 | PatchCore p50 | PatchCore p99 | °C | throttles |
|---|---|---|---|---|---|---|
| 1 | 200.1 | 206.91 | 48.84 | 59.67 | 56.0 | 0 |
| 2 | 202.92 | 275.89 | 52.29 | 61.66 | 56.0 | 0 |
| 3 | 204.91 | 235.8 | 49.85 | 59.57 | 57.0 | 0 |
| 4 | 217.35 | 272.21 | 52.6 | 66.19 | 56.0 | 0 |
| 5 | 209.26 | 259.8 | 52.53 | 67.32 | 57.0 | 0 |
| 6 | 206.54 | 285.07 | 52.52 | 71.97 | 56.0 | 0 |
| 7 | 207.58 | 258.74 | 52.44 | 64.98 | 56.0 | 0 |
| 8 | 207.49 | 306.81 | 52.59 | 74.99 | 57.0 | 0 |
| 9 | 191.99 | 249.1 | 51.43 | 60.86 | 55.0 | 0 |
| 10 | 190.95 | 250.27 | 50.31 | 60.82 | 57.0 | 0 |
