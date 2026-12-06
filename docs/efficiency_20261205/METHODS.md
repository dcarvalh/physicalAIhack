# How each efficiency number was measured

For the pitch and Q&A (6 Dec). Every number on the /efficiency page and in docs/pitch/PITCH_PACK.md comes from one of
the tests below, run on the robot laptop: Intel Core Ultra X9 388H (Panther Lake), OpenVINO 2026.5, on AC power,
balanced power profile.

## How we measure (same for every test)

- **Latency:** p50 (typical) and p99 (worst 1 in 100) over many repeated runs, after warm-up runs that are thrown away.
  Inputs are the same as in the loop: two 1280×720 camera frames for the policy, one 256×256 crop for PatchCore.
- **Energy:** Intel RAPL package counter (CPU + iGPU + NPU on one chip), read from `/sys/class/powercap`. We first measure
  the laptop idle, then subtract idle power, so "mJ per inference" is only the extra energy the model costs.
- **Temperature and throttling:** package temperature sensor and the kernel's thermal-throttle counter, once per second.
- **Cross-check:** Intel's own `benchmark_app` gives the same picture as our script (PatchCore NPU 28.9 ms vs our 29.2 ms).
- Tools: `src/metrics/bench_models.py` (per-device bench, soak), `src/metrics/telemetry.py` (1 Hz power/temperature
  log during real arm runs), `src/vla/check_studio_export.py` (accuracy vs recorded demos).

## Number by number

| Number | Test | What we changed to get it | Source |
|---|---|---|---|
| **Pi0.5 policy 183 ms per 50-move chunk, 58× faster and 28× less energy than CPU** | Same exported model run on CPU and on iGPU, same inputs; CPU 10,636 ms / 155 J vs iGPU 183 ms / 5.6 J | Exported from Physical AI Studio to OpenVINO FP16 and run on the iGPU with an explicit device (never AUTO, which picks the CPU). Before OpenVINO the policy ran in PyTorch at ~1–2 s per chunk | `pi05/RESULTS_PI05.md` |
| **PatchCore 29 ms, 155 mJ per view on the NPU, 9× less energy than CPU** | Same PatchCore model on CPU, iGPU, NPU: CPU 41 ms / 1,409 mJ, iGPU 8 ms / 292 mJ, NPU 29 ms / 155 mJ | Exported from Anomalib to OpenVINO with a fixed input size (the NPU needs static shapes). The iGPU is faster but uses ~2× the energy and is busy with the policy, so we chose the NPU | `pi05/RESULTS_PI05.md`, `pi05/BENCHMARK_APP.md` |
| **INT8: 1.7× smaller, 22 % faster, same accuracy** | Compressed copy vs original: speed on the iGPU (183 → 142 ms), size (6.5 → 3.8 GB), and accuracy = average joint error vs recorded human demos (pick 1.68 → 1.80, place 1.35 → 1.25; within noise). Then 4/4 bricks placed on the arm with INT8 | NNCF INT8 weight-only compression, the same function Studio's "Optimize to INT8" button calls. We did not quantise activations: other teams saw the arm drift by 27–38° with that | `pi05_int8_accuracy/README.md` |
| **Arm waits 215 → 0 ms per chunk; place 6.0 → 3.5 s** | Real arm, 4 bricks each, A/B: run B1 (old way) vs B2/B3 (new way), logged per chunk | The next chunk is computed in a background thread while the arm is still moving (`--async-chunks`), and a phase ends as soon as the brick is released instead of waiting 1 s for stillness (`--end-on-event`). Kept because: wait < 30 ms, 0 late ticks, 4/4 placed | `runs/PHASE_B_NOTES.md` |
| **Start-up 18 → 2 s** | Model load time cold vs with the OpenVINO model cache | Turned on OpenVINO's CACHE_DIR, so the compiled model is saved and reused | `pi05/COMPILE_PI05.md` |
| **10 min full load: max 57 °C, 43 °C headroom, 0 throttling** | Soak test: policy chunk + 4 PatchCore views back to back for 600 s, far more than the real loop asks; latency logged per minute (flat, 191–217 ms) | Nothing to fix: shows the chip has room to spare | `pi05/SOAK_PI05.md` |
| **~610–660 J per sorted brick (~10 W)** | Real arm runs with the telemetry log on: whole package energy between brick events, idle included | Comes down with cycle time (≈ 10 W × seconds per brick); the async change above shortens the cycle | `runs/*/SUMMARY.json` |
| **Inference is 2–3 % of the cycle** | Per-brick logs of the arm runs: time inside model calls vs total cycle time | Shows the bottleneck is arm motion, not compute; next step is faster motion, not a bigger chip | `runs/*/cycles.jsonl` |
| **Both models at once: 281 ms + 38 ms at 25.7 W** | Policy on iGPU and PatchCore on NPU run flat out together for 30 s | Shows they can share the chip; in the loop they take turns, so each runs at its solo speed | `pi05/RESULTS_PI05.md` |

## Honest limits

- PatchCore in the loop is ~60 ms per view, not 29 ms: ~30 ms is Python cropping and masking outside the NPU call. Next
  fix: move that pre-processing into the OpenVINO graph.
- Some tests ran with Studio's backend open (it was tracking a training job); numbers may be slightly pessimistic.
- J per brick includes waiting time (for example a person handing a brick in), so it compares runs only roughly.

## Q&A: how each number on the efficiency page is computed (checked in code, 6 Dec 13:15)

| On the page | Source | Computation |
|---|---|---|
| Package power (live) | telemetry CSV, 1 row/s | newest RAPL package-0 watts (CPU + iGPU + NPU; not screen, not arm motors) |
| Chip temperature (live) | telemetry CSV | newest package sensor; throttles = kernel throttle counter now minus at file start |
| Policy, last chunk (live) | sort_cycle.py `chunk()` | wall time of `predict_action_chunk` only (OpenVINO iGPU), mean per chunk over the brick's pick + place |
| Inspection, last view (live) | inspector.py `run()` | PatchCore time per view on the NPU **including Python image preprocessing**, so above the 29 ms pure-inference bench |
| Time per brick (live) | brick events | median `cycle_s` of placed bricks in this run |
| Energy per sorted brick | telemetry package-0_J | RAPL joules between consecutive brick events, averaged; idle included (chip only) |
| Before → after boxes, KPI 183 / 29 ms | src/metrics/bench_models.py | same exported model per device, 3 warm-up calls, then p50 over N calls; energy = RAPL over the timed calls minus idle watts measured first ("net mJ") |
| Thermal headroom | bench soak, 10 min | Tjmax from hwmon (100 °C) minus max package temp; 0 = no throttle-counter increase |
| Inference share | runs/sort/*/cycles.jsonl | (chunks × policy ms + inspection ms) / cycle time, newest run |
| Arm wait 215 → 0 ms | cycles.jsonl `stall_ms` | time the 30 Hz loop waited for the next chunk, sync vs async run on the real arm |
