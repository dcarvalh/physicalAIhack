# src/metrics: efficiency numbers (latency, energy, temperature)

For the "System efficiency" rubric: latency per inference step, thermal headroom, power on Core Ultra.
Everything reads Linux sysfs (RAPL energy counters, thermal zones, NPU busy time, iGPU idle residency); nothing
needs root once the RAPL counters are readable:

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj     # once per boot
```

| Script | What | Output |
|---|---|---|
| `telemetry.py` | 1 Hz CSV: package/psys W, cumulative J, package °C, NPU and iGPU busy %, iGPU MHz, throttle count. `sort_master --real` starts it. | `runs/telemetry-*.csv` (dashboard: power, °C, J per brick) |
| `bench.py` | any one IR on CPU/GPU/NPU: p50/p99 ms, compile time, net mJ per inference | `runs/bench/bench-*.json` |
| `ov_benchmark_app.py` | OpenVINO's own `benchmark_app` on PatchCore (default) or any `--model path[:shape]`, per device | `runs/bench/benchmark_app-*.json`, markdown with the exact commands |
| `bench_models.py` | **our real models**: SmolVLA pick + place (FP16, INT8 if present) on CPU/iGPU, PatchCore on CPU/GPU/NPU, policy-on-iGPU + PatchCore-on-NPU at the same time, optional thermal soak | `runs/bench/models-*.json`, `runs/bench/bench-*.json` (PatchCore rows, for the dashboard), a markdown table |

Run on the robot laptop with the arm idle and Studio closed (Studio's backend uses the iGPU):

```bash
PY=~/physical-ai-studio/application/backend/.venv/bin/python
PYTHONPATH=src $PY -m metrics.bench_models --md docs/efficiency_20261205/RESULTS.md          # ~15 min
PYTHONPATH=src $PY -m metrics.bench_models --only soak --soak 600 --md docs/efficiency_20261205/SOAK.md   # 10 min
```

Energy is net of idle: the script first measures idle package power (`--idle-s`, default 20 s) and subtracts it,
so mJ per inference is what the inference itself costs. Package power (RAPL `package-0`) covers CPU + iGPU + NPU.
