# Milestone, 5 Dec 2026 ~19:30: the SO-101 sorts bricks on its own

**The full sort cycle runs end to end on the real arm:** a learned pick, a scripted inspection with PatchCore, and a learned place onto the plate the verdict chose, in one program, with no Studio at run time and no human in the loop.

The loop and the arm work. **The inspection does not yet:** every brick so far was called defective because PatchCore reacts to the gripper, not the brick. That is the next thing to fix.

## How to run it

On the robot laptop, from the main checkout (`~/physicalAIhack`). Details: the "Sort cycle" section of `CLAUDE.md`.

```bash
python3 src/vla/sort_master.py                      # dry run: 12 checks, nothing moves
python3 src/vla/sort_master.py --real --bricks 3    # real: waits for a typed "go"
```

Stop: Ctrl+C or `touch src/vla/STOP` (the arm holds its pose). Optional live view: `python3 src/dashboard/server.py` → http://localhost:8765.

## What runs

| Phase | What | Model or script |
|---|---|---|
| PRESENT | pick a brick | SmolVLA pick `smolvla_pick_2cam_v1` (Studio model `8a4d0568…`), task "pick up a brick" |
| FREEZE | lift to the inspection pose | script |
| INSPECT | 4 wrist angles, a side-D415 photo each | PatchCore (trained on good bricks only), worst view decides |
| UNROTATE | settle on the place start pose, from below | script |
| PLACE | put the brick on the plate | SmolVLA place `smolvla_place_2cam_v1` (`cee317ce…`), "place the brick on the green plate" / "... blue plate" |
| RETURN | back to the start pose | script |

Code: `src/vla/sort_master.py` (checks, then runs the loop), `src/vla/sort_cycle.py` (Mike: the loop), `src/vla/poses.json` (poses, inspection crop), `src/vision/` (PatchCore), `src/dashboard/` (Peter: live dashboard). Models were trained in Physical AI Studio on Modal (H100/H200) from 53 pick and 51 place demos, 2 cameras at 640x360, and run on the Intel iGPU (OpenVINO); PatchCore runs on the NPU.

## Results (both runs from `sort_master.py`)

| Run | Brick | Pick | Inspection (4 views, threshold 0.96) | Plate | Place | Cycle |
|---|---|---|---|---|---|---|
| 19:21 | 1 | done, 9.7 s | good, good, **bad 1.00**, good | blue | released, 5.1 s | 41.0 s |
| 19:25 | 1 | 3 tries, all timed out (40 s each) | — | — | — | skipped |
| 19:25 | 2 | done, 27.4 s | good, good, **bad 1.00** (brick outside crop), good | blue | released, then timed out waiting for "still" | 73.7 s |
| 19:25 | 3 | done, 16.6 s | **bad 1.00**, good, **bad 1.00**, good | blue | released, then timed out waiting for "still" | 62.9 s |

- **Pick:** 3 of 4 bricks picked; 3 of 6 attempts. Brick 1 of run 2 was on the table but all 3 tries missed: "closed past a brick", "lifted, waiting for still", "closing".
- **Place:** every picked brick was released on the blue plate side.
- **Inspection:** 3 of 3 bricks (all good bricks) called **defect**. Roll +33 scored 1.00 on every brick. The heatmaps are hot on the **gripper fingers**, never on the brick: [run 1 view 3](milestone_20261205/run1_b1_view3_false_defect.jpg), [run 2 brick 2 view 3](milestone_20261205/run2_b2_view3_false_defect.jpg), [run 2 brick 3 view 1](milestone_20261205/run2_b3_view1_false_defect.jpg); a good view for comparison: [brick 3 view 4](milestone_20261205/run2_b3_view4_good.jpg). Logs: `milestone_20261205/run*_cycles.jsonl`.
- **Speed:** 86-101 ms per 50-action chunk on the iGPU inside the loop (62 ms offline).

## What to fix next

1. **Inspection (most important).** PatchCore flags the gripper. Options: mask the gripper out of the crop or tighten it around the brick, drop or retake roll +33, require 2 bad views instead of 1, and retrain on photos taken by the loop itself (same gripper pose as at run time). Today's scores are effectively 0 or 1, so one odd view flips the verdict.
2. **Brick-presence check before the pick** (Peter): a small OpenCV check on the overhead camera; if no brick is in the pick area, the arm doesn't move instead of searching for 40 s.
3. **Judges too strict:** the models keep moving a little after lifting or releasing, so the 1 s "still" rule timed out 3 times after the job was done. Loosen it, or end on "lifted" / "released".
4. **Pick misses:** check where brick 1 of run 2 lay against the demo coverage (`src/vla/brick_heatmap.py`).
5. **Smoother model motion:** blend each new chunk over 5 ticks, as Studio does (the loop switches at once).

## Fixed today on the way

- The inspection crop in `poses.json` was not the box PatchCore was trained on; it is now `[470, 75, 440, 440]` (pixel-checked against the training crops).
- Studio drove the leader arm once after a USB replug (stale port cache, `docs/STUDIO_BUGS.md` #1). The loop opens the arm by serial and doesn't use Studio, so this can't happen there.

Plan and status page: https://claude.ai/artifact/EwiEoJZmpY2aDD7ZwajE3E · Model run procedures: `docs/PLACE_RUN_HANDOFF.md` · Full log: `DAVID_INTEL_CLAUDE_RECORD_OF_WORK.md`.
