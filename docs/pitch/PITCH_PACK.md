# Pitch pack (Peter, 6 Dec 12:25)

For whoever builds the slides. Judging: Sun 14:00, 4 min pitch + live demo + 4 min Q&A; judges are Intel engineers.
Rubric (25 each): Task success · Intel tech integration · System efficiency · Creativity & presentation (incl. product thinking).
Images: `docs/pitch/img/` (real photos only; never use generated pictures of bricks or arms).
Full numbers and method: `docs/efficiency_20261205/BEFORE_AFTER.md`, dashboard `/efficiency` page.

## Recommended structure ("layout E": live run on Intel's own pipeline)
Arm starts at 0:20 and runs the whole pitch; dashboard on a second screen.

| Time | Slide | Say / show |
|---|---|---|
| 0:00 | 1. Title: "The QC cell that only learned what good looks like" + `s1_title_station_overhead.jpg` | Start `./sort --real`. Defects are rare and new ones appear; ours learned only good bricks. |
| 0:30 | 2. Spine: PERCEIVE → DETECT → REASON → EXECUTE → OPTIMIZE, each with Intel tool, engine, number | "We followed your 7 setup steps end to end." |
| 1:15 | 3. Live: judge marks a brick (`b002_v02_good_0.422.jpg` vs `b003_v02_bad_1.311.jpg`, `wrist_roll_sweep_8_views.jpg`) | Heatmap lights up on the mark, brick goes to blue. |
| 2:00 | 4. Three decisions (below) | one sentence each |
| 2:40 | 5. Measured, not claimed: `before_after_chain.png`, `thermal_soak.png`, `policy_per_device.png`, `patchcore_per_device.png` | "Inference is ~3 % of a cycle; time goes to motion." |
| 3:15 | 6. As a product: bricks/hour, Wh per 1,000 bricks, new part = ~10 min of good photos, no cloud at run time | |
| 3:40 | 7. Scorecard: 4 rubric rows with our evidence; one honest gap; next steps | Questions? |

Backups: pick fails twice → `--hand-pick` (inspection + place stay live). Arm dead → backup video.

## Spine (slide 2)
| Stage | What | Engine | Number |
|---|---|---|---|
| PERCEIVE | 2× RealSense D415 + wrist cam, exposure locked, one 30 Hz loop | CPU | p99 tick 33.5 ms |
| DETECT | Anomalib PatchCore v5, good bricks only, 4 wrist-roll views, brick-masked score | NPU, OpenVINO static input (**only if check_v5_device = 0 flips**, else CPU) | offline 11/11 defects caught, 2/20 good rejected |
| REASON | state machine, worst view decides the plate, judges, STOP/E-STOP | CPU | – |
| EXECUTE | Pi0.5 VLA pick + place; Physical AI Studio record → Modal → OpenVINO export → `physicalai.InferenceModel` | Arc iGPU FP16 | 183 ms/chunk vs 10,636 ms CPU (58×, 28× less energy) |
| OPTIMIZE | NNCF INT8 weight-only, async chunks, OpenVINO model cache, RAPL telemetry | all | see below |

## Measured numbers (Pi0.5, Core Ultra X9 388H, OpenVINO 2026.5)
- Policy chunk: CPU 10,636 ms → iGPU 183 ms (58× faster, 28× less energy).
- INT8 (NNCF, iGPU): 142 ms (−22 %), 6.5 → 3.8 GB, accuracy within noise of FP16; 4/4 placed on the arm.
- Async chunks: arm wait 215 → 0 ms per chunk; place 6.0 → 3.5 s; 0 late ticks.
- Start-up: OpenVINO model cache 18.1 → 1.9 s (in the loop 22.7 → 3.1 s).
- PatchCore per inference (MVP detector bench): CPU 40.9 ms / 1,409 mJ, iGPU 8.3 ms / 292 mJ, NPU 29.2 ms / 155 mJ (9× less energy than CPU). v5 bench pending; replace when it lands.
- Policy + PatchCore together: 281 ms + 38 ms at 25.7 W (they share memory bandwidth).
- 10-min soak: 19.3 W average, max 57 °C (43 °C headroom), 0 throttles.
- Energy: ~610–660 J per brick in the measured runs (whole package, idle included; ≈ 10 W × cycle time, so it falls as cycles get faster); inference ≈ 2–3 % of cycle time.
- Arm runs: Pi0.5 seven-brick runs 6/7 and 5/7 sorted; 3/3 first-try picks; 41–46 s per brick.

## Slide 5 exact content: "Measured, not claimed" (Peter 12:45: efficiency story goes on the slides; /efficiency page only for Q&A)

Title: **Every model on the right Intel engine, measured**

| What we changed | Before | After | Gain |
|---|---|---|---|
| Pi0.5 policy: Studio → OpenVINO FP16, CPU → iGPU | 10.6 s, 155 J per chunk | 183 ms, 5.6 J | 58× faster, 28× less energy |
| PatchCore inspection: CPU → NPU (fixed input size) | 1,409 mJ per view | 155 mJ (29 ms) | 9× less energy, iGPU left free |
| NNCF INT8 weight-only (Studio's own hook) | 6.5 GB, 183 ms | 3.8 GB, 142 ms | 1.7× smaller, 22 % faster, same accuracy, 4/4 placed |
| Next chunk predicted while the arm moves | arm waits 215 ms per chunk, place 6.0 s | 0 ms, 3.5 s | −42 % place time |
| OpenVINO model cache | start-up 18 s | 2 s | 9× |

Footer line: 10 min full load: max 57 °C, 0 throttling · inference ≈ 2–3 % of each cycle · ~610–660 J per brick (≈ 10 W).
Method line (small): Intel RAPL package energy net of idle · p50 over repeated runs after warm-up · cross-checked with
OpenVINO benchmark_app (NPU 28.9 vs 29.2 ms). Sources per number: `docs/efficiency_20261205/METHODS.md`.

## Product numbers (slide 6)
- Measured: ~10 W for the whole chip package, so energy per brick = ~10 W × cycle time: 610–660 J at the 57–60 s cycles of the measured runs (b1, b3) → ~170–185 Wh per 1,000 bricks, ~60 bricks/hour. At the 41–46 s cycles of the 7-brick runs that is ~450 J (estimate, not measured). The live dashboard shows the current run's own average, so it will differ with cycle time.
- New part = ~10 min of good-part photos (no defect data needed).
- One laptop, no cloud at run time; Studio only for record/train/export.

## Three decisions (slide 4)
1. Gripper fooled PatchCore (heatmap hot on fingers, all goods called defects) → score only inside the brick mask, tight crop, per-view thresholds → 11/11 caught offline.
2. Stay on Intel's chain: Studio → Modal → OpenVINO export → InferenceModel with explicit device; 10.6 s → 0.18 s per chunk.
3. Arm stopped waiting: next chunk predicted while moving (lead 9 ticks) → place 6.0 → 3.5 s.

## Claims rules (important)
- Do NOT claim Robotics AI Suite unless Peter confirms which component was used (calibration is our own ChArUco + MuJoCo scripts).
- Say "PatchCore on the NPU" only if the v5 detector runs there in the demo (check_v5_device 0 flips, `-- --detector-device NPU`).
- Say "Pi0.5", not a version number; the efficiency numbers were measured on an earlier Pi0.5 export of the same size.
- Never use generated images; never say ACT/SmolVLA is the demo policy (it's Pi0.5).
- Honest gap for slide 7: pick sometimes needs a retry; one inspection miss in 3 marked bricks in an earlier run.

Peter's draft deck (same content, built by his agent): https://claude.ai/artifact/4MhRuC5ENrAV8gUUDEXunj — private to Peter, ask him to share if useful.
