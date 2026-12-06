# pi05_v3 pick: INT8 vs FP16 (6 Dec 12:41)

INT8 = NNCF INT8_SYM weights only (`physicalai.export.hooks.compress_weights_openvino_int8_sym`), run on a copy:
`~/int8_variants/pi05_v3_pick/openvino_int8` (not in git; 6.1 -> 3.6 GB, 22 s). Original `~/vla-models/pi05_pick_2cam_v2` untouched.
Check: `check_studio_export.py GPU`, DS=~/vla-recordings/pick_2cam_v2, episodes 0 15 30 45 (single-brick) 55 70 85 100 (multi-brick),
6 samples each = 48 per run. FP16 run twice to measure Pi0.5's per-call noise.

| run | mean joint err | sd | single-brick eps | multi-brick eps | ms per chunk (median) |
|---|---|---|---|---|---|
| FP16 run 1 | 0.99 | 0.43 | 0.95 | 1.02 | 179 |
| FP16 run 2 | 1.04 | 0.51 | 1.01 | 1.07 | 180 |
| INT8 | 0.98 | 0.38 | 1.05 | 0.91 | 137 |

INT8 is inside the FP16 run-to-run spread and passes the keep rule (INT8 <= FP16 + 5 %). 24 % faster per chunk. Default pick since 6 Dec 13:05; first arm run: 3 picks, all first try (4.4-10.2 s), 34.3-34.7 s per brick, 179-233 ms per chunk in the loop.
