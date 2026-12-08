# Phase B (docs/how-we-worked/notes/PLAN_WHILE_PICK_TRAINS.md): Pi0.5 place on the arm, hand-fed bricks, 6 Dec 05:26-06:00

All 3 runs: `sort_master.py --real --hand-pick --bricks 4`, MVP PatchCore inspector (threshold 0.635, NPU), Studio
running (tracks the Modal pick training), telemetry on. Run folders next to this file (cycles.jsonl, telemetry, SUMMARY.json).

| Run | Place model | Flags | placed | place_s | policy_ms | arm wait per chunk | late ticks | cycle_s | J/brick |
|---|---|---|---|---|---|---|---|---|---|
| b1_pi05_sync | Pi0.5 FP16 | – | 4/4 | 6.0 | 229 | 215 ms | 0 | 60.0 | 612 |
| b2_pi05_async_event | Pi0.5 FP16 | --async-chunks --async-lead 9 --end-on-event | 4/4 | 3.5 | 233 | 0 ms | 0 | 83.4* | 863* |
| b3_pi05_int8_async_event | Pi0.5 INT8 (~/int8_variants) | same as B2 | 4/4 | 3.5 | 184 | 0 ms | 0 | 56.7 | 660 |

\* B2 brick 1 waited ~90 s for the human before "Enter" (cycle 151 s); without it B2 cycles average 61 s. cycle_s and
J/brick include the human hand-in time, so they compare runs only roughly.

**Keep rules (decided before the run):**
- Async + end-on-event: stall 0 ms (< 30), 0 late ticks, 4/4 placed, motion "yeah kind of" smooth (human) -> **KEEP**.
  Place phase 6.0 -> 3.5 s (-42 %).
- INT8 place: A2 error -7 % vs FP16 (pass), B3 placed 4/4 -> **passes the rule**; policy 229 -> 184 ms per chunk on the
  arm (iGPU). Switching the demo loop to INT8 is Peter's call.

**Inspection (MVP detector, human truth):**
- B1: good/green, marked/blue, good/green, brick 4 green (truth not given).
- B2: good/green, good/green, marked/blue (one bad view had the brick partly outside the crop), brick 4 green (truth not given).
- B3: good/green, **marked brick called GOOD -> green (miss; max view score 0.476)**, brick 3 green, brick 4 green (truth not given).
- So far 1 miss out of 3 marked bricks seen; 0 false alarms in the confirmed good bricks.

**B4 PatchCore latency in the loop** (`runs/inspect/decisions.jsonl`, B3 bricks 3-4): ~60 ms per view (59-63 ms), the
first view of each brick 112-132 ms; alone on the NPU it is 29 ms (BENCHMARK_APP.md). About 30 ms per view is outside
the NPU call (Python crop, brick mask, pre-processing); the first view also pays a warm-up. Candidate for C1
(pre-processing in the OpenVINO graph).
