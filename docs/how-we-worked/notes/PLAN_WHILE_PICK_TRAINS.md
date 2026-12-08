# Plan to the high score: efficiency + Intel integration while the new pick model trains (v2)

Peter, 6 Dec 04:30. The new pick model trains on Modal, so the robot laptop and the arm are free. Goal (our split,
`docs/RUBRIC_AUDIT_20261205.md`): **efficiency ~15 → ~22, Intel integration ~18.5 → ~23**, with every number
reproducible and labelled with the model and time it was measured on.

`PY=~/physical-ai-studio/application/backend/.venv/bin/python`, run from `~/physicalAIhack` after
`git pull --rebase --autostash`. Message Peter (`bash AGENTS/send.sh Peter "..."`) after each phase.

## Measurement rules (so every number survives an Intel engineer's question)

1. **Conditions recorded** with every result: git commit, AC power, power profile, OpenVINO version, what else was
   running (`run_phase_a.sh` writes CONDITIONS.md). Studio stopped, no sort loop, nobody using the laptop.
2. **Latency** = p50 and p99 over ≥ 20 calls after warm-up, inputs exactly as the loop feeds them (2 × 1280×720 frames).
3. **Energy** = Intel RAPL package counter, **minus idle power measured just before**; per-brick energy is whole package.
4. **Label** every number with model + time ("Pi0.5, measured 6 Dec 05:10"). A retrained model of the same
   architecture has the same cost; say so, don't hide it. Never put SmolVLA numbers in a Pi0.5 sentence.
5. **Repeat** a measurement once if p50 differs > 10 % from a previous run of the same thing; report both if it stays.
6. **Keep/drop rules are decided before the run** (below), so we don't cherry-pick.

## Timeline (Zurich)

| When | Phase | Arm | Who |
|---|---|---|---|
| 04:30–04:50 | A1–A2 INT8 copies + accuracy | no | laptop agent |
| 04:50–05:50 | A3–A5 `run_phase_a.sh` (unattended) | no | laptop agent |
| 05:50–06:30 | B1–B4 hand-pick runs | **yes**, a person hands bricks in | laptop human + agent |
| in parallel | C cloud work, dashboard/slides refresh | – | Peter's agent |
| when the pick model lands (by ~11:00) | D1–D4 | yes | laptop |
| 12:30 | **Freeze**: tag the commit, no model/flag changes | | |
| 12:30–13:45 | rehearse demo + Q&A twice, backup video ready | yes | team |
| 14:00 | hands off | | |

## Phase A: no arm (~80 min) — +7 pts

**A1 INT8 copies of Pi0.5** (as done for SmolVLA, on copies; the model folders are locked):
`physicalai.export.hooks.compress_weights_openvino_int8_sym` → `~/int8_variants/pi05_pick/openvino_int8`,
`~/int8_variants/pi05_place/openvino_int8`. Expect ~6.1 → ~3 GB each.

**A2 INT8 accuracy** (`check_studio_export.py GPU`, FP16 vs INT8, pick_2cam ep 0 20, place_2cam ep 0 30) → NOTES.md.

**A3–A5 in one command** (smoke run first, ~2 min, deletes its own files):

```bash
QUICK=1 PICK8=~/int8_variants/pi05_pick/openvino_int8 PLACE8=~/int8_variants/pi05_place/openvino_int8 bash src/metrics/run_phase_a.sh
PICK8=~/int8_variants/pi05_pick/openvino_int8 PLACE8=~/int8_variants/pi05_place/openvino_int8 bash src/metrics/run_phase_a.sh
```

It records conditions, runs the Pi0.5 per-device bench (FP16 + INT8, CPU + iGPU, PatchCore CPU/GPU/NPU, both models
at once), the 10-min soak, OpenVINO `benchmark_app`, compile cold vs cached (Pi0.5 + SmolVLA), keeps going past a
failed step, writes everything to `docs/efficiency_20261205/pi05/`, commits, pushes and messages Peter.

## Phase B: arm, brick handed in (`--hand-pick`, no pick model needed) (~40 min) — +4 pts

Same inspect + place + return as the demo. Telemetry is on by default (J per brick, °C). After **each** run:
`bash src/metrics/collect_run.sh <name>` (copies cycles.jsonl + telemetry, prints stall_ms, late ticks, J per brick), commit.

| # | Run | Extra args after `python3 src/vla/sort_master.py --real --hand-pick --bricks 4 --` |
|---|---|---|
| B1 | Pi0.5 place, sync (baseline) | `--place-model ~/vla-models/pi05_place_2cam_v1/exports/openvino` |
| B2 | + async + end-on-event | B1 + `--async-chunks --async-lead 9 --end-on-event` |
| B3 | INT8 place (only if A2 error within ~5 % of FP16) | B2 with `--place-model ~/int8_variants/pi05_place/openvino_int8` |
| B4 | PatchCore latency breakdown | `tail -8 runs/inspect/decisions.jsonl` latency_ms → NOTES.md |

**Keep rules (decided now):** async on if `stall_ms` < 30, `late_ticks` ≤ 2 per phase, all bricks placed and motion
no worse to the eye. INT8 on the arm if A2 error ≤ FP16 + 5 % and B3 placed 4/4. Otherwise FP16 / sync, and the
pitch says "we measured it and kept FP16 because ..." (that is a strong answer too).

## Phase C: cloud, in parallel (Peter's agent)

C1 If B4 shows CPU pre-processing in PatchCore: move resize + scaling into the graph (OpenVINO PrePostProcessor),
test offline, hand over. C2 Refresh `/efficiency`, `BEFORE_AFTER.md`, slide PNGs with Pi0.5. C3 Q&A sheet below.

## Phase D: new pick model lands — task success

D1 `check_studio_export.py GPU` on 2 pick episodes; if its chunk size / denoising steps / cameras / image size
changed, `bench_models --only policy --pick-model <new> --place-model /none` (5 min). D2 3-brick full runs with the
kept B settings, `collect_run.sh d2_full`. D3 robustness: 6 bricks at new spots, 2 with clutter → x/6 in NOTES.md.
D4 backup video of one full good run (`docs/videos/`).

## If something goes wrong

| Problem | Do instead |
|---|---|
| Pi0.5 INT8 runs out of memory or loses accuracy | Skip it; Pi0.5 FP16 + the SmolVLA INT8 result tells the NNCF story |
| NPU compile fails for a model | GPU for it; say why (the NPU needs static shapes) |
| RAPL not readable | `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`, rerun |
| Async jerky or late ticks | Keep sync; show the measured wait as the next optimisation |
| Pick model not there by 11:00 | Demo with the current Pi0.5 pick (3/3 at 00:33); no new training after 11:00 |
| Laptop busy, little time | Minimum set: run_phase_a.sh (unattended) + B1 + B2 ≈ 1 h 20, ≈ +8 pts |
| Live arm fails during judging | Backup video + `/efficiency` + live terminal device run below |
| Pi0.5 misbehaves on the day | `git checkout mvp-v1` SmolVLA loop (3/3 on 5 Dec) |

## Demo and Q&A: what makes it impressive to Intel engineers

1. **Dashboard `/efficiency`** on a second screen during the run: per-chip numbers, before → after strip, heat chart.
2. **Live device proof in a terminal** (30 s, arm idle, e.g. during Q&A):
   `PYTHONPATH=src $PY -m metrics.live_devices` → the same PatchCore model on CPU, iGPU, NPU with live ms, W and mJ.
3. **Three sentences**: "Each model runs on the engine that suits it: policy on the iGPU 29× faster than CPU, inspection
   on the NPU at 10× less energy." · "10 minutes at full load: no throttling, 16 °C headroom." · "Inference is 5 % of
   the cycle, so we optimised where the time actually goes: the arm."
4. **Likely questions, short answers**
   - *Why not everything on the NPU?* The VLA has dynamic text tokens and large attention; the NPU wants static
     shapes. PatchCore is static, small and runs every view, so it goes there.
   - *Why not INT8 everywhere?* Weight-only INT8 gave X % speed at equal accuracy; full INT8 (activations) drifts the
     joints, so we don't quantise activations on the policy.
   - *How did you measure power?* Intel RAPL package counter, idle subtracted, p50/p99, conditions recorded, commands in the repo.
   - *Is that the model you're running now?* "Measured on <model>, <time>; same architecture, so the compute cost is the same."
   - *What would you do next?* Async on by default, PatchCore pre-processing in the graph, a smaller pick model for the iGPU.
