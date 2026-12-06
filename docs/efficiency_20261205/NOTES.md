# Efficiency notes, robot laptop (5 Dec 2026)

## Step 2: INT8 policies (done 22:50)
Studio's "Optimize to INT8" writes into the model folders, which are locked (chattr +i, frozen MVP). So the same
function Studio calls (`physicalai.export.hooks.compress_weights_openvino_int8_sym`, NNCF INT8_SYM weights only) was
run on copies: `~/int8_variants/{pick,place}/openvino_int8` (not in git). 776 MB -> 442 MB each, ~19 s each.

## Step 3: INT8 vs FP16 accuracy (check_studio_export.py, GPU)
Mean joint error vs recorded actions over 6 samples (3 frames x 360p/720p):

| model | episode | FP16 | INT8 |
|---|---|---|---|
| pick 8a4d0568 | 20 | 2.17 | 2.17 |
| place cee317ce | 30 (green) | 3.18 | 3.22 |

INT8 = FP16 within noise (SmolVLA samples noise per call). The loop stays on FP16 (Peter decides).

## Step 0 + 1
Smoke test OK (PatchCore CPU 40 ms, GPU 8.5 ms, NPU 28.7 ms p50; numbers discarded). RAPL already readable, no sudo
needed. Power profile: balanced. On AC.

## Steps 4-5: done 6 Dec 01:05-01:22 (Studio stopped, laptop idle, AC, profile balanced)
RESULTS.md + SOAK.md, raw JSON/CSV copied here. A first attempt at 23:06 was aborted (laptop needed).
- SmolVLA chunk on iGPU: FP16 64-65 ms, INT8 55 ms (-14 %), net energy -12 % (pick 1729 -> 1524 mJ, place 1673 -> 1408 mJ).
  CPU: ~1.9-2.0 s per chunk (30x slower). INT8 weights 463 MB vs 813 MB.
- PatchCore per view: GPU 8.5 ms / 259 mJ, NPU 29 ms / 111 mJ (lowest energy, 13 W), CPU 43 ms / 1105 mJ.
- Loop split (policy iGPU + PatchCore NPU at once): policy p50 86 ms, PatchCore p50 69 ms, 24.7 W package.
- Soak 600 s: avg 19.6 W (idle 8.5 W), max 84 C (critical 100 C, 16 C headroom), 0 throttles, policy p50 flat 70-76 ms.
- The 4 'torch' error rows (bench tried exports/torch) were removed from RESULTS.md; bench_models now skips dirs without .xml.
