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

## Steps 4-5: NOT DONE YET
Started 23:06 (Studio stopped), aborted 23:08 because the laptop was needed. Re-run when idle:
`PYTHONPATH=src $PY -m metrics.bench_models --md docs/efficiency_20261205/RESULTS.md --int8 pick=$HOME/int8_variants/pick/openvino_int8 --int8 place=$HOME/int8_variants/place/openvino_int8`
then the soak. The one row measured before the abort: pick FP16 on CPU p50 1602 ms (start temp 95 C after the
PatchCore training of the other session: not idle).
