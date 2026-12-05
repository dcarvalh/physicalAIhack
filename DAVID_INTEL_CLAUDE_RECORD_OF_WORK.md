# David: Intel hackathon, Claude record of work

Dated log of Claude's work on this laptop (agent name Peter, git user dcarvalh), newest last. Started 5 Dec 2026 ~14:20; earlier entries are in `PETER_INTEL_CLAUDE_RECORD_OF_WORK.md`.

## 2026-12-05 ~14:15: First real test cycle (pick_test/place_test), key-repeat bug fixed
- Pick 0: kept by the judge, 383 frames at 29 Hz, saved and read back fine (3 cameras 1280×720, gripper 28 → 46 open → 18 on the brick). Inspection sweep: 12 sharp views, brick fully visible in all; in views 0, 9-11 it sticks out of the bottom of the crop (sits lower in the gripper than in the probe) → move the crop ~60 px down in software later.
- Bug: the space that starts an episode (GO / hand-over) was read again as "keep" in the episode's first frame (held/auto-repeated key): place 0 kept after 6 frames (leader re-locked, Peter couldn't move it), pick 1 after 2 frames. Fix: `KEY_GRACE_S = 1.0` in `record_pick.py`, space/Enter ignored for the first second of an episode. The test datasets are throwaway.

## 2026-12-05 ~14:20: Inspect without the wrist rotation (Peter)
- Peter: the full roll sweep isn't needed, only that the arm gets to the right place. `record_pick.py` inspect now glides to `inspect`, waits 0.8 s (b = defect), saves one side-camera view + crop + meta, and logs the max joint error to the `inspect` pose (WARNING > 4) and whether the brick is seen (WARNING if not). `--sweep` = the old 12-view sweep. Fake-robot tested both modes.
- Record of work moves to this file from now on (git commits as dcarvalh).
