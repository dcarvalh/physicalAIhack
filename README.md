# physicalAIhack: SO-101 brick sorter on one Intel Core Ultra laptop

The SO-101 arm picks a Duplo brick, shows it to a side camera, decides good or defect, and puts it on the green
(good) or blue (defect) plate. Then it does the next brick. Everything runs locally on the laptop: Core Ultra X9 388H
with OpenVINO 2026.5, the policies on the iGPU and the defect detector on the NPU. No cloud and no Studio at run time.

## How it works

One program, `src/vla/sort_cycle.py`, runs the arm, the three cameras and the models. `./sort` starts it.

| Step | What happens | How |
|---|---|---|
| Pick | grasp a brick and lift it | **Pi0.5 VLA** (learned), task "pick up a brick", overhead + wrist camera |
| Inspect | glide to the side D415, turn the wrist to 4 angles (−98°, −33°, +33°, +98°), one photo each | script; **PatchCore v5** scores each photo, the worst view decides |
| Place | put the brick on the plate | **Pi0.5 VLA** (learned), task "place the brick on the green plate" / "… blue plate" |
| Return | back to the pick start pose | script |

Speed-ups in the loop: the next action chunk is computed in a background thread while the arm moves
(`--async-chunks --async-lead 9`, the arm never waits), and pick/place end as soon as the brick is lifted or released
(`--end-on-event`). Both are on by default; `--sync` turns them off.

## Models (defaults)

| Part | Name | What | Device |
|---|---|---|---|
| Pick | `pi05_v3_int8` | Pi0.5, fine-tuned on 103 teleop demos (53 single-brick + 50 multi-brick), 8 epochs; INT8 weight-only copy (6.1 → 3.6 GB) | iGPU |
| Place | `pi05_v1_int8` | Pi0.5, 51 demos (26 green, 25 blue); one model for both plates, the task text picks the plate; INT8 weight-only | iGPU |
| Detector | `patchcore_v5` | PatchCore (Anomalib), trained on 340 photos of good bricks only; 330 px crop on the brick, grey outside it; per-view thresholds | NPU backbone + CPU FP32 search |

Pi0.5 was trained in Physical AI Studio on Modal and exported to OpenVINO FP16. The INT8 copies use NNCF INT8_SYM
weight compression (the function behind Studio's "Optimize to INT8"). The models are not in git (the repo is public);
they live on the robot laptop. All models and paths: `config/models/{pick,place,detector}.toml`, or `./sort --list`.

The detector runs split because the whole model in FP16 on the NPU flips 276 of 344 verdicts. The backbone runs on
the NPU and the nearest-neighbour search runs on the CPU in FP32, with 0 flips
([DETECTOR_V5_NPU.md](docs/efficiency_20261205/DETECTOR_V5_NPU.md)). Offline it caught 11/11 visible defects and
rejected 2/20 good bricks. Marks hidden under the gripper fingers are not seen.

## Results and efficiency (robot laptop, 6 Dec 2026)

Each column is one 3-brick arm run with real picks. Energy is the whole package for the whole run (start-up and
homing included), divided by the number of bricks. The dashboard counts only between brick events (~300 J for 12:50).

| | MVP (5 Dec 20:01, tag `mvp-v1`) | Pi0.5, sync loop (6 Dec 06:39) | Now (6 Dec 12:50) |
|---|---|---|---|
| Models | SmolVLA pick + place, PatchCore v1 | Pi0.5 pick v2 + place v1, PatchCore v1 | Pi0.5 pick v3 + place v1 INT8, PatchCore v5 |
| Result | 3/3 sorted right | 3/3 picked first try, all called good | 3/3 picked first try, 2 green + 1 blue |
| Time per brick | 50–93 s | 41–46 s | 34 s |
| Arm wait per new action chunk | not logged | ~255 ms | 0 ms |
| Energy per brick | not logged | ~820 J (13.7 W avg) | ~365 J (8.8 W avg) |

- **INT8 pick on the arm.** The run that started at 13:05 is still going. Its first 3 picks were all first try
  (4.4–10.2 s) and each brick took 34.3–34.7 s.
- **Heat.** The 12:50 run peaked at 72 °C with 0 throttling.
- **Policy chunk (50 actions) on the iGPU.** Pick INT8 137 ms vs FP16 180 ms; place INT8 184 vs 229 ms. Accuracy
  against recorded demos is within FP16's run-to-run noise. The CPU takes 10.6 s per chunk, so the iGPU is 58× faster
  and uses 28× less energy.
- **Detector per view.** 37–47 ms for the model with the NPU split, ~65 ms in the loop including crop and mask.
- **Start-up.** Policy load drops from 18 s to 2–3 s with the OpenVINO model cache (`~/.cache/sort_ov`).
- **10-minute full-load soak.** Max 57 °C, 0 throttling. Inference is a few % of the cycle, so arm motion is the
  bottleneck.

How each number was measured: [docs/efficiency_20261205/METHODS.md](docs/efficiency_20261205/METHODS.md).

## Run it

From the main checkout on the robot laptop:

```bash
./sort --list                    # models per part (* = default)
./sort                           # dry run: checks Python, models, arm, cameras; nothing moves
./sort --real                    # sort forever with the defaults (--bricks N to stop after N placed)
./sort --real --mvp              # the frozen MVP setup
./sort --stop                    # or Ctrl+C: drop the brick, glide to the start pose
./sort --estop                   # or Ctrl+C twice: freeze where it is
```

`--real` also opens the live dashboard at http://localhost:8765 (efficiency page: `/efficiency`). Logs go to
`runs/sort/<time>_<pick>-<place>-<detector>/` (`sort.log`, `cycles.jsonl`, inspection photos). All options:
`./sort --help` and `CLAUDE.md` → "Sort cycle".

## Repository

| Folder | What |
|---|---|
| [src/vla](src/vla/README.md) | the sort loop, arm scripts, recording and dataset tools |
| [src/vision](src/vision/README.md) | defect detector (PatchCore v5, MVP inspector), photo collection, training |
| [src/dashboard](src/dashboard/README.md) | live results page and efficiency page |
| [src/metrics](src/metrics/README.md) | latency, energy and temperature benchmarks |
| [src/voice](src/voice/README.md) | optional spoken narration (`./sort --voice`) |
| [src/classic](src/classic/README.md), [src/data-collect](src/data-collect/README.md) | MuJoCo/Isaac Sim station and demo collector (not used by the final loop) |
| [calibrations](calibrations/stable/README.md) | known-good arm calibrations; restore them, never recalibrate |
| docs/ | [MVP](docs/MVP_20261205.md), [efficiency](docs/efficiency_20261205/), [pitch](docs/pitch/PITCH_PACK.md), [Studio bugs](docs/STUDIO_BUGS.md) |
