# Detector v5 on the NPU: why the model is split (6 Dec 2026)

**Short version:** putting the whole v5 PatchCore on the NPU is bad. The NPU computes in FP16, and PatchCore's
memory-bank distance loses so much precision that good/bad verdicts flip. So the model is **split**: the feature
backbone runs on the NPU, the memory-bank nearest-neighbour search + anomaly map run on the CPU in FP32.
Same verdicts as the CPU, faster than the CPU. Code: `src/vision/detector_v5.py` (`SplitPatchCore`).

## The matrix

"Flips" = views whose good/bad verdict changes compared with the full model on the CPU (the reference the v5
per-view thresholds 0.183-0.277 were set on). Zero flips = switching device changes no sorting decision.

| v5 detector runs on | Views checked | Verdict flips vs CPU | Max score diff vs CPU | Time per view (crop + model) | Usable |
|---|---|---|---|---|---|
| CPU, whole model (reference, before) | 344 | 0 (reference) | 0 | 48-62 ms | yes |
| **NPU, whole model** | 344 | **276 of 344 (80 %)** | **0.883** | 75 ms | **no** |
| **NPU backbone + CPU FP32 search (split, now)** | 344 | **0** | **0.0012** | **37-47 ms** | **yes (default)** |
| iGPU backbone + CPU FP32 search (`--detector-device GPU`) | 344 | 0 | 0.0018 | 31 ms (CPU 51 same run) | yes (shares the iGPU with the policy) |

Times are medians over the 344 views, several runs (the laptop's load changes them by ~10 ms; the split was
faster than the CPU in every run). First quick test of the whole NPU model: 11 of 20 views flipped (run
1206-0846_v2_v5), then confirmed on all 344.

Model alone (no crop/mask, random input, 10 inferences): v5 CPU 45.8 ms, NPU 44.7 ms; MVP CPU 42.8 ms, NPU 36.0 ms.

### What "unusable" looks like (whole model on the NPU, run 1206-0846_v2_v5)

Every view with a brick scored ~0.7-0.9 on the NPU, whatever its CPU score, so the order is lost and no threshold
can fix it (it is not a shift, re-calibrating would not help):

| View | Roll | CPU score | NPU score | Threshold |
|---|---|---|---|---|
| b001 v00 | -98 | 0.094 | 0.752 | 0.277 |
| b001 v01 | -33 | 0.104 | 0.726 | 0.183 |
| b003 v01 | -33 | 0.214 | 0.281 | 0.183 |
| b002 v02 | +33 | 0.404 | 1.117 | 0.250 |
| b004 v00 | -98 | 0.113 | 0.881 | 0.277 |

### Why

PatchCore scores a patch by its distance to the nearest of 3,481 stored good-patch features (1,536 numbers each),
computed as |x|^2 + |m|^2 - 2 x.m. Those are large numbers that nearly cancel; in FP16 the difference is mostly
rounding noise. v5's score (top 1 % of the map minus its median) is a small difference again, so the noise
dominates. The backbone (ResNet-style convolutions) is fine in FP16, so only the search moves to the CPU.

## Setup of the check

- 344 views = every `runs/sort*/*/frames/*roll*.png` saved by the loop up to 6 Dec 12:20 (56 called bad on CPU).
- Python = the Studio venv the loop runs in (OpenVINO 2026.5); same result in `~/anomalib-env`. 3 repeats: identical.
- Script: `detector_v5_npu/check_flips.py` (run from the main checkout, see its header). Raw numbers:
  `detector_v5_npu/results.json`.
- Not yet measured: energy per view of the split (the 5 Dec MVP numbers were NPU 155 mJ vs CPU 1,409 mJ per view).

## How to choose the device in the loop

- `./sort ...` → v5 on the NPU split (default, from `src/vision/vision.toml` `[models] device`).
- `./sort --detector-cpu ...` (= `--detector-device CPU`) → v5 all on the CPU.
- `./sort --detector-device GPU ...` → backbone on the iGPU + CPU search (0 flips, fastest, but the iGPU also
  runs the Pi0.5 policy; energy not measured).
- The run log says which one loaded: `detector v5 loaded on NPU backbone + CPU search` (or `CPU`).
- If the NPU is missing or the split fails, v5 falls back to the CPU by itself and says so in the log.
- The frozen MVP detector (`patchcore_v1`) is unchanged and ignores the flag.
