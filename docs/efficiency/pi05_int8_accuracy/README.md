# Pi0.5 INT8 vs FP16 accuracy (A2 of docs/how-we-worked/notes/PLAN_WHILE_PICK_TRAINS.md), measured 6 Dec 04:35

INT8 = NNCF INT8_SYM weight-only (`physicalai.export.hooks.compress_weights_openvino_int8_sym`, Studio's own hook) on
copies in `~/int8_variants/pi05_{pick,place}/openvino_int8` (not in git); originals in `~/vla-models/` untouched.
6.1 GB -> 3.6 GB each, ~25 s each. `check_studio_export.py GPU`, mean joint error vs recorded actions, 8 samples each.

| Pi0.5 model | episodes | FP16 mean err | INT8 mean err | INT8 vs FP16 | ms per chunk on iGPU (in this check) |
|---|---|---|---|---|---|
| pick_2cam_v1 | 0, 20 | 1.68 | 1.80 | +7 % | 215 -> 152 |
| place_2cam_v1 | 0, 30 | 1.35 | 1.25 | -7 % | 197 -> 150 |

Plan keep rule (INT8 err <= FP16 + 5 %): place passes (B3 runs); pick is +7 %, within sample noise (Pi0.5 samples
noise per call; single samples range 0.9-3.4), so not counted as a pass.

## Notes on Phase A (docs/efficiency/pi05/, 6 Dec 04:37-04:59)
- Studio backend was RUNNING during Phase A on purpose: it tracks the Modal training of pi05_pick_2cam_v2 (job
  89a538ab, started 04:13); stopping it could lose the job. CONDITIONS.md says "YES-stop-it" for that reason. The
  dashboard server was stopped for the run (its process matches the same check).
- Pi0.5 INT8 on CPU failed to compile (`Exception from src/inference/src/cpp/core.cpp:117`, first line only); not
  investigated (CPU is not used for the policy). INT8 on the iGPU works: pick 183 -> 142 ms (-22 %), place 194 -> 149 ms
  (-23 %), energy per chunk -21 % / -24 %.
