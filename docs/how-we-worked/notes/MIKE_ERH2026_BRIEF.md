# ERH 2026 · Intel Physical AI Challenge: brief

## TL;DR

- **Task:** pick a brick → good or defective? → put it in the right bin.
- **Must use:** a **VLA** (SmolVLA) + **Anomalib** + **OpenVINO** on the laptop.
- **Score:** 4 × 25 points. Only 25 are for sorting. The rest: Intel chips, measured efficiency, creativity + presentation.

---

## 1. Our pipeline

```
1. SmolVLA "pick the brick"          grabs any brick, lifts it (ends holding it)
2. SCRIPT: inspection                moves the arm to the SAVED inspection pose
     4 photos, wrist +90° each       then turns the wrist back
     per photo: find brick (YOLOE) → fixed-size square crop → PatchCore score
3. Highest of the 4 scores > threshold?
     no  → SmolVLA "place it in the good bin"
     yes → SmolVLA "place it in the defect bin"
4. Next brick                        (+ a safe stop)
```

- **Why a script for inspection:** the VLA is not exact, the script is. → Every inspection photo looks the same → the detector works.
- **Inspection pose:** one arm pose, saved **once by hand** at setup, with the brick in front of the inspection camera.
- **Models:** SmolVLA (1 model, 3 texts) + PatchCore = **2 trained models**. YOLOE is pretrained (no training).

**Rules from Intel's slides:**

- A **VLA is required**.
- The defect result must reach the policy as a signal (our task text does this).
- In the live demo, **explain the architecture and the optimization choices**.

---

## 2. Scoring and how to stand out

- **Task success (25):** accuracy, cycle time, shifted objects, clutter → pick demos with varied positions and clutter.
- **Intel tech (25):** NPU / iGPU, OpenVINO → PatchCore on the NPU, SmolVLA on the iGPU, YOLOE through OpenVINO.
- **Efficiency (25):** latency, thermal headroom, power → **measure and show a table** (CPU vs iGPU vs NPU, per step and per cycle). "Judges want evidence, not claims."
- **Creativity (25):** live screen with camera, heatmap, score, decision, latency. Present it as a factory quality-check station.

---

## 3. Defect detector

- **Anomalib** = the library. **PatchCore** = the model we use (it handles small shifts; PaDiM does not).
- **It learns only good bricks.** Anything different enough = defect.
- **Output:** a score + a heatmap. **Threshold** = the line between good and bad scores.
- **Photos:** take them **with the inspection script** (brick in the gripper by hand or by teleop).
  - **100+ good**, every brick color. Used for training.
  - **20–50 defective.** Only for the threshold and the test.
- **Keep the setup fixed:** lock the camera (exposure, white balance, focus), plain background, a lamp.
- **Crop:** find the brick in each photo → crop a **square of the same size every time**.
- **Several photos:** use the **highest** score, never the average.
- **Limit:** the 2 sides that touch the gripper fingers are never seen.
- **Install:** Anomalib v2.7.0 in its own venv. Trains on the laptop in 3–5 min. Export to OpenVINO.

**Finding the brick (YOLOE):**

- Normal YOLO knows only 80 COCO classes (no "brick"). **YOLOE** takes a text prompt: `model.set_classes(["toy brick"])`.
- Exports to OpenVINO in one line, runs on `intel:gpu` / `intel:npu` / `intel:cpu`.
- **Test it on 10–20 inspection photos first.** Fallback: compare with a photo of the empty spot.

---

## 4. Policy and task texts

- **One dataset, 3 texts, train once.** In Studio, set the task text per episode before Start.
- **At run time,** the script sends one of the **same exact texts**.

| Text | Demos | Start | End |
|---|---|---|---|
| "pick the brick" | ~50 | Home | Brick held and lifted |
| "place it in the good bin" | ~20 | Near the inspection pose | Home |
| "place it in the defect bin" | ~20 | Near the inspection pose | Home |

- Vary brick positions and add clutter in the pick demos.
- Mark the inspection pose for the leader arm (tape), so the place demos start near it.
- Review episodes and delete bad ones.

---

## 5. Training and running

| What | Where |
|---|---|
| SmolVLA training | Modal: $100 per person. GPUs: A10G < A100 < H100 |
| PatchCore training | Laptop iGPU (free) |
| Live demo | Laptop, everything through OpenVINO |

- Run SmolVLA outside the UI with OpenVINO PhysicalAI `InferenceModel(...)`.
- **Modal:** jobs keep billing even if Studio is closed. Max 24 h per job.

---

## 6. Build order

1. **Inspection setup:** choose the inspection camera, plain background, lamp, lock the camera. Save `INSPECTION_POSE`. Check the wrist can turn 3 × 90°.
2. **Inspection script:** pose → wait still → photo → wrist +90° (× 4) → wrist back. Find the brick → crop.
3. **Detector:** collect photos with the script → train PatchCore → threshold → test → export.
4. **Policy:** record the 3 texts → train SmolVLA on Modal → export.
5. **Main loop:** pick → inspect → choose text → place. Safe stop. Test, add demos where it fails, measure.
