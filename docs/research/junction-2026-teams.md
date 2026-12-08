# Junction 2026 Intel Physical AI Challenge: past teams, ranked for our Zurich entry

Compiled 4 Dec 2026 (hack night) for the Zurich Intel Physical AI Challenge, 4 to 6 Dec.
Junction 2026 (Helsinki) had the **same brief**: an SO-101 arm on an Intel Core Ultra laptop inspects Duplo bricks and sorts good from defective.

**How the teams are ranked:** by how useful each one is to *our* plan, **not** by their Junction placing.
Our plan: PatchCore defect detection on the **NPU**, an ACT policy on the **iGPU** via OpenVINO, and a **scripted pick-and-place fallback**.
Zurich scores four categories, 25 points each: task success, Intel tech integration, system efficiency, and creativity plus presentation.

**Link check (4 Dec, 21:30 CET):** links marked ✅ were opened and loaded today. Links marked ☑️ were found by our research earlier today, but the recheck hit GitHub rate limits, so they were not reopened.

---

## Quick index

| # | Team | Junction placing | Approach in one line | Links |
|---|------|------------------|----------------------|-------|
| 1 | Ricotta Pi | **2nd** | pi0.5 VLA on the iGPU, PatchCore on the NPU | repo, video, blog |
| 2 | NightShift | unknown | ACT picks + SmolVLA places on the iGPU, PatchCore on the NPU | repo |
| 3 | DLSJ | unknown | MolmoAct2 VLA + residual RL, NPU inspection ensemble | site, repo, Hugging Face |
| 4 | Brick Inspection Cell | unknown | SmolVLA/ACT, 3 cameras | repo |
| 5 | CheckurAI | unknown | 3 ACT skills, PatchCore on 3 views | repo |
| 6 | NeatPick | unknown | Policy on the NPU, trial benchmark mode | repo |
| 7 | SortSense / Pix | unknown | Scripted arm, PatchCore NPU vs CPU power numbers | repo |
| 8 | Brick-sorter | unknown | PatchCore + YOLO must agree | repo |
| 9 | Byte Vinci | unknown | Re-grip to inspect hidden faces | repo, video |
| 10 | THampton-1 / clzhouuu | unknown | Rotate 4x90 for PatchCore, metrics report | repo |
| 11 | Brickcell | unknown | Classical IK, 7-view scan, CPU only | site, repo |
| 12 | Biddy | unknown | INT8 PatchCore on the NPU | repo |
| 13 | chessnok | unknown | IK picking, troubleshooting log | repo |
| 14 | Abdullah12has | unknown | ACT/SmolVLA grid of 32 runs, MuJoCo | repo |

1st and 3rd place at Junction were not found online. Only 2nd place (Ricotta Pi) has a confirmed placing.

---

## Challenge brief and rubric sources

- **Junction brief** (same task as ours): https://github.com/emiliodallatorre/hackjunction2026-intel/blob/main/guidelines/CHALLENGE.md ☑️
  Asks: how few demos, robustness to new positions, loop speed on CPU/GPU/NPU. Likes anomaly-triggered re-grasp and OpenVINO quantisation.
- **Junction rubric copy** (30% task success, 30% Intel tech, 20% dataset and pipeline, 20% efficiency): https://github.com/iloos/junction-2026 ☑️
- **Zurich official rubric** (kickoff slide, 4 Dec), 25 points each:
  1. Task success: accuracy, cycle time, robustness to shifted objects and clutter
  2. Intel tech integration: NPU/iGPU offload, OpenVINO, Robotics AI Suite
  3. System efficiency: latency per inference step, thermal headroom, power on Core Ultra
  4. Creativity and presentation: original ideas beyond the baseline, product presentation
  There is **no dataset category** in Zurich, unlike Junction.

---

## 1. Ricotta Pi (2nd place at Junction)

- Repo: https://github.com/emiliodallatorre/hackjunction2026-intel ✅
- Video: https://youtu.be/i87zoaiSM1U ✅
- Blog post: https://github.com/emiliodallatorre/emiliodallatorre/blob/main/src/content/posts/second-place-at-junction-2026-with-ricotta-pi.md ☑️

**Approach:** fine-tuned pi0.5 VLA (trained on Modal) runs on the iGPU via OpenVINO FP16; PatchCore defect detection runs on the NPU.
**Key numbers:** 316 demos; about 105 ms per action chunk on the iGPU.
**What to steal:** the clean NPU/iGPU split story for judges; their repo also holds the full challenge guidelines.

## 2. NightShift

- Repo: https://github.com/AndreiLAB/junction-helsinki-2026-intel-challenge-nightshift ☑️

**Approach:** ACT for picking and SmolVLA for placing, both on the iGPU; PatchCore on the NPU.
**Key numbers:** ACT 12 ms per step on the iGPU; PatchCore 181 ms on the NPU; SmolVLA 104 ms; 4 of 4 autonomous runs.
**What to steal:** closest match to our plan. ACT on the iGPU at 12 ms is a strong efficiency number to beat or match.

## 3. DLSJ ("Adaptive Inspection: End to End")

- Project site: https://shashankdurgad.github.io/dlsj/ ✅
- Repo: https://github.com/shashankdurgad/dlsj ✅
- Hugging Face collection (datasets, fine-tuned model, digital twin): https://huggingface.co/collections/akoniti/so-101-duplo-inspection-data-vla-digital-twin-6af9610802014765d70d3423 ✅
  Contains: dlsj-canonical, dlsj-teleop-campaign1, dlsj-posttrain-v3-1, dlsj-molmoact2-ft-8k, dlsj-so101-twin.

**Approach:** MolmoAct2 VLA plus residual RL trained in an Isaac digital twin; detection ensemble on the NPU.
**Key numbers:** 1,106 demos; INT8 VLA on the iGPU 313 ms; NPU detection ensemble 6 ms.
**What to steal:** the NPU inspection ensemble plus a re-inspect gate, before/after ms and joule tables, action chunking during motion. Skip the big VLA, the Isaac twin and the RL: too much for 40 hours.

## 4. Brick Inspection Cell

- Repo: https://github.com/Iamfle4ka/brick-inspection-cell ☑️

**Approach:** SmolVLA and ACT with 3 cameras.
**Key numbers:** 259 demos.
**What to steal:** their note that PaDiM failed, so stick with PatchCore.

## 5. CheckurAI

- Repo: https://github.com/bristiana/checkurai ✅

**Approach:** 3 separate ACT skills; PatchCore on 3 views; ArUco marker correction built into the OpenVINO graph.
**What to steal:** split the task into small ACT skills; ArUco-based position correction for robustness to shifted objects.

## 6. NeatPick

- Repo: https://github.com/Kan-A-POL1/NeatPick ☑️

**Approach:** policy runs on the NPU; a trial benchmark mode; pause-and-correct demos.
**What to steal:** a built-in benchmark mode for the efficiency score; pause-and-correct for faster demo collection.

## 7. SortSense / Pix

- Repo: https://github.com/saliha006/Pix ✅

**Approach:** scripted arm motion with PatchCore inspection.
**Key numbers:** PatchCore on the NPU 29 ms at 9 W vs on the CPU 36 ms at 40 W.
**What to steal:** a power comparison table like theirs for the efficiency category. Warning: INT8 quantisation shifts PatchCore thresholds, so recalibrate after quantising.

## 8. Brick-sorter

- Repo: https://github.com/Ahmed-Berrada/brick-sorter ☑️

**Approach:** PatchCore and YOLO must agree before a brick is called defective.
**What to steal:** two-model agreement to cut false rejects. Warning: their ACT failed because of a 145-degree calibration mismatch, so check arm calibration before recording demos.

## 9. Byte Vinci

- Repo: https://github.com/andreceve/junction-2026-intel-robotic-physical-ai-challenge ☑️
- Video: https://www.youtube.com/watch?v=fDdRyTmyP8A ✅

**Approach:** re-grip the brick to inspect faces the camera could not see.
**What to steal:** re-grip for hidden faces, a good creativity point.

## 10. THampton-1 / clzhouuu

- Repo: https://github.com/THampton-1/Junction2026_Intel_Robot_Arm ✅ (fork of clzhouuu/Junction2026_Intel_Robot_Arm)

**Approach:** rotate the brick 4 x 90 degrees in front of the camera for PatchCore.
**What to steal:** their pitfalls list and the metrics report (reports/INTEL_CHALLENGE_METRICS.md) as a template for our numbers.

## 11. Brickcell

- Project site: https://fhl-08.github.io/tarotCardJunction26/ ✅ ("Autonomous End-to-End Robotic Inspection")
- Repo: https://github.com/ecemguvener/JunctionHack ☑️

**Approach:** classical inverse kinematics, a 7-view scan, CPU only.
**What to steal:** the multi-view scan idea and the classical IK route for our scripted fallback.

## 12. Biddy

- Repo: https://github.com/jonibeach/biddy ☑️

**Approach:** INT8 PatchCore on the NPU.
**What to steal:** train Anomalib on the CPU, because the GPU crashed for them.

## 13. chessnok

- Repo: https://github.com/chessnok/HackJunction2026 ☑️

**Approach:** IK-based picking.
**What to steal:** their troubleshooting log, useful when the hardware misbehaves.

## 14. Abdullah12has

- Repo: https://github.com/Abdullah12has/junction-intel-robotics ☑️

**Approach:** a grid of 32 ACT and SmolVLA training runs, plus MuJoCo simulation.
**What to steal:** their hyperparameter results to pick ACT settings without our own sweep.

---

## Other learning material

- **Ilia Larchenko talk**, 1st place RoboEval at CoRL 2026 (9 min): https://www.youtube.com/watch?v=LhbqENZuh1o ✅
  Code: https://github.com/IliaLarchenko/RoboEvalSolution
  Takeaways: clean, consistent demos matter most; tune inference knobs such as chunk speed; scripted motion is fine for sorting; skip RL in a 40-hour hack.

## Our own planning docs (Peter's)

These are Claude artifacts and are **private to Peter** unless he shares them. Ask Peter for access if a link does not open.

- Winning plan: https://claude.ai/artifact/FgnKFJEBbPJNHJ29yy6YsN
- Junction team write-ups (longer notes on each team above): https://claude.ai/artifact/VwXBDzfo97SbFsXyNjKfoD
- Effort per rubric category plan: https://claude.ai/artifact/BcYhoPMUf192WZ82Y2tUDH
- OpenVINO playbook: https://claude.ai/artifact/Y44wkjqEwazmaBHiizmvFB
