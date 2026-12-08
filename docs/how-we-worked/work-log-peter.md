# Peter Intel Claude record of work

## 2026-12-04 — LeRobot install on HP OmniBook Ultra (Core Ultra X9 388H, Ubuntu)
- No previous LeRobot install found. Clean install per official guide (huggingface/lerobot docs/source/installation.mdx).
- Miniforge at ~/miniforge3; conda env `lerobot312` (Python 3.12, ffmpeg 7.1.1, git). Current LeRobot requires Python >=3.12, not 3.10.
- `git clone https://github.com/huggingface/lerobot ~/lerobot && pip install -e ".[feetech]"` -> lerobot 0.7.1.
- Use: `source ~/miniforge3/bin/activate lerobot312`
- Note: an unused py3.10 env `lerobot` also exists (failed install); can be deleted.
- Open: serial port needs dialout group (sudo); second arm not yet plugged in; GitHub CLI now logged in as peterk05 (gh in lerobot312 env).

## 2026-12-04 — OpenVINO / Anomalib env on the same laptop (Arc B390 iGPU, Panther Lake NPU)
- Followed docs/ERH2026_SETUP.md. Anomalib env in its own venv (separate from lerobot312): `~/anomalib-env` (Python 3.12, uv) with anomalib 2.8.0 [openvino,xpu], torch 2.15.0+xpu, openvino 2026.5.0, nncf 3.5.0.
  - Install: `uv venv ~/anomalib-env --python 3.12 && VIRTUAL_ENV=~/anomalib-env uv pip install "anomalib[openvino,xpu]==2.8.0" --extra-index-url https://download.pytorch.org/whl/xpu --index-strategy unsafe-best-match`
  - Gotcha: without the PyTorch XPU index, uv silently falls back to anomalib 2.0.0 with no torch (triton-xpu is not on PyPI).
- Scratch env `~/ov-env` (system Python 3.14, openvino + nncf + CPU torch) used for the first test; can be deleted.
- Result: `ov.Core().available_devices` = ['CPU'] only; `torch.xpu.is_available()` = False. Kernel drivers (xe, intel_vpu) and NPU firmware are loaded; user-space GPU/NPU runtimes are missing.
- CPU baseline: benchmark_app ResNet-50 (1x3x224x224, FP16-compressed IR), `-hint latency`: median 11.4 ms, 85 FPS.
- Open: Peter must run `sudo bash ~/intel_setup_sudo.sh` (Intel Edge Pack `intel-edge-base-standard`, includes intel-edge-npu and intel-edge-graphics-core) and reboot; then re-check devices and benchmark GPU and NPU.

## 2026-12-04 22:10 — Physical AI Studio (organizers' erh2026 branch) on the laptop
- Cloned open-edge-platform/physical-ai-studio@erh2026 to ~/physical-ai-studio (per docs/ERH2026_SETUP.md).
- Installed uv (~/.local/bin), Node 22 in conda env `studio-ui`; `uv sync --extra xpu` (backend, Python 3.13, lerobot 0.7) and `npm install` (UI).
- Running: backend `uv run --extra xpu physicalai-studio serve` (log ~/studio-backend.log, :7860), UI `npm run start` (log ~/studio-ui.log, http://localhost:3000).
- Intel Edge Pack drivers NOT yet installed: ~/intel_setup_sudo.sh (needs `sudo`, then reboot). Also adds dialout/render/video groups.
- Arms: only one USB serial (/dev/ttyACM0) seen; motors 1-6 not responding (likely no power supply). Calibration pending.

## 2026-12-04 23:05 — Arm board swap / servo setup troubleshooting
- Studio servo ID setup failed: "Motor 'gripper' (model 'sts3215') was not found" — scan at all baud rates found no servo -> power/cable/jumper issue on the board side.
- Board swapped; new board serial 5B8E115559 on /dev/ttyACM0. Port is root:dialout 660 after each replug. ~/intel_setup_sudo.sh was run (intel now in dialout/render; Edge Pack repo added) but needs reboot/re-login to take effect.
- No Studio robots saved yet; no process holding the port.
- After reboot: run ~/start_studio.sh (Studio backend + UI). Quick workaround without reboot: `sudo chmod 666 /dev/ttyACM*`.

## 2026-12-05 00:10 — Both arms calibrated in Physical AI Studio
- Leader: /dev/ttyACM1 (serial 5C93149332). Follower: /dev/ttyACM0 (serial 5B8E115559, new board).
- Leader wrist_flex fix: servo had a stale multi-turn count (read -3639 with offset 0) -> power-cycled the arm; then homing must be done with wrist_flex halfway between its stops. Final leader wrist_flex range 902-3226.
- Calibrations stored in Studio DB (~/.local/share/physicalai/data/physicalai.db, project_robots payload). DO NOT recalibrate after recording demos.
- Next: teleop trial via Studio (Environment -> Dataset -> Start episode).

## 2026-12-05 00:45 — Arm health check + cameras
- Ports via hub: leader 5C93149332 -> /dev/ttyACM0, follower 5B8E115559 -> /dev/ttyACM1 (Studio matches by serial; port names don't matter). ~/fix_arm_ports.sh = udev rule (1a86:55d3 MODE 0666).
- Health check: all 12 motors respond, positions within calibrated ranges, EEPROM offsets == Studio-saved calibration.
- WARNING: follower supply reads 5.4 V (Studio expects >=7 V for follower / 12 V brick). Check power bricks not swapped.
- Cameras: 2x Intel RealSense D415 (one on USB3 port 4.4.4, one on USB2 port 2.2 -> move to USB3) + built-in HP 5MP. Third external camera not detected.

## 2026-12-05 00:00 — Edge Pack install failed silently; fix script
- After the reboot OpenVINO still saw only CPU. Cause: `apt install intel-edge-base-standard` in ~/intel_setup_sudo.sh was refused. On 26.04 it pins Kobuk PPA builds (libigdgmm12 22.10.0, libze1 1.32.0, intel-gsc 1.2.0) that aren't in the Ubuntu archive.
- Fix: `sudo bash ~/intel_edgepack_fix_sudo.sh` adds the Kobuk snapshot source exactly as Intel's Edge Pack APT page shows for Resolute (snapshot 20260830T100000Z, key 0C0E6AF955CE463C03FC51574D098D70AFBE5E1F), installs Edge Pack, and adds a tmpfiles rule so RAPL energy counters are readable each boot. Dry run (apt -s with that source) resolves: intel-opencl-icd + libze-intel-gpu1 26.27, intel-level-zero-npu/fw/compiler 1.38.0, libze1 1.32.0. Then reboot.
- Team OpenVINO scripts (device_check, bench, bench_policy, export_patchcore, async_policy, telemetry) copied to ~/openvino-tools; tested with ~/anomalib-env on CPU: ResNet-50 p50 9.9 ms, p99 11.4 ms, cached compile 0.02 s.

## 2026-12-05 01:15 — GPU and NPU working; first per-device benchmarks
- Second gotcha: with the Kobuk source added, `apt install -y intel-edge-base-standard` still stops because Edge Pack downgrades 6 Mesa packages to Intel's pinned build. Fix: `sudo bash ~/intel_edgepack_install_sudo.sh` (`apt install -y --allow-downgrades intel-edge-base-standard` + RAPL read rule), then reboot.
- Installed: intel-edge-base-standard 1.0~resolute13, libze-intel-gpu1 26.27.39122.14, intel-level-zero-npu 1.38.0.
- `ov.Core().available_devices` = ['CPU', 'GPU', 'NPU']: Arc B390 iGPU, NPU "Intel AI Boost" (arch 5010). `torch.xpu.is_available()` = True in ~/anomalib-env.
- `python ~/openvino-tools/bench.py ~/ov-models/resnet50.xml --n 200 --idle-s 15` (ResNet-50 FP16 IR, 1x3x224x224, LATENCY hint; idle 3.3 W package):

| Device | p50 ms | p99 ms | package W | net mJ/inference | cached compile s |
|---|---|---|---|---|---|
| CPU | 11.31 | 13.40 | 39.9 | 418.5 | 0.028 |
| GPU | 0.97 | 1.05 | 32.6 | 28.8 | 0.023 |
| NPU | 1.29 | 2.45 | 15.2 | 16.5 | 0.013 |

- Takeaway: GPU is fastest (11.7x CPU); NPU is ~9x faster than CPU and uses the least energy per inference (25x less than CPU, 1.7x less than GPU) at half the GPU's power. Raw JSON in ~/openvino-tools/runs/bench/.
- Next: export PatchCore (export_patchcore.py) and an ACT policy, and benchmark them on each device.

## 2026-12-05 01:30 — Vision model choice (research)
- Recommendation: Anomalib PatchCore on NPU (FP16, static 1x3x256x256, coreset ~0.01), trained on ~200 REAL good inspection crops, not on Isaac Sim renders (sim-to-real gap inflates anomaly scores; anomaly models don't use labelled defects anyway).
- Use Isaac Sim data for a YOLO11n brick locator (top camera) + 50-100 real labelled frames; optional sim-marked bricks for a YOLO11n-cls second opinion (reject only if both agree, as Brick-sorter did).
- Evidence: Ricotta Pi PatchCore on 181 good imgs AUROC 1.00; NightShift AUROC 0.95, NPU 181 ms (big bank) vs Pix 29 ms (small bank); PaDiM failed for Brick Inspection Cell (AUROC 0.21-0.68).
- Fallbacks: YOLO11n-cls on real crops (inspection); colour + RealSense depth (localisation). Decision point: if PatchCore NPU p50 > 50 ms, shrink coreset, else move to GPU.
- Doc: https://claude.ai/artifact/V9V6CvwJG1RCAAdZ3qB8Mx
- Open: what Isaac Sim renders now (views, defects, labels?); what counts as a defect in Zurich.

## 2026-12-05 01:25 — Session context saved
- Added docs/SESSION_CONTEXT.md: laptop setup (Claude Code, LeRobot, Studio, driver and port scripts), OpenVINO on CPU/GPU/NPU with the benchmark table, arm serials and power, wrist_flex calibration lessons, cameras, plan and gates, next steps.
- Checked live: leader 5C93149332 on /dev/ttyACM0, follower 5B8E115559 on /dev/ttyACM1; 2x D415 (one still on a USB 2 port) + USB2.0_CAM1 wrist cam visible.

## 2026-12-05 01:40 — Vision plan updated after reading Michal's add-classic branch
- add-classic = classic sorter in MuJoCo (not Isaac Sim): colour mask + D415 depth top-face fit for brick pose, IK grasp, inspection at fixed inspection_xyz in front of calibrated `inspection` D415.
- Defect model plugs in via station.toml `inspector = "module:inspect"`, signature `inspect(brick, inspection_frame, wrist_frame) -> str` (routes key good/bad). Mock decides by colour today.
- Plan change: YOLO locator demoted to backup (colour+depth already works). PatchCore crops = project inspection_xyz through calibration -> fixed 256x256; capture ~200 real good crops with the arm holding bricks (jaws + 4 grasp directions in-distribution). MuJoCo renders not useful for vision training.
- Doc updated: https://claude.ai/artifact/V9V6CvwJG1RCAAdZ3qB8Mx

## 2026-12-05 02:30 — Camera survey and recommended cell layout
- Captured frames from all 4 laptop cameras (2x D415 colour+depth, wrist USB2.0_CAM1, HP webcam). Both D415s now on USB 3.2. HP colour stream is black; IR works but only sees the user. Wrist cam is overexposed (lock exposure with v4l2-ctl).
- Findings: side D415 (…698) faces the room (coat rack, people, laptops); overhead D415 (…627) was off its mount; laptops, bottle and cables sit inside the work area.
- Recommended layout (cm from the follower base, x right, y up, z to the room): overhead D415 at (0, 68, 8) pointing straight down, from the pole stand at x −55; inspection D415 at (−17, 14, 36), 28 cm from the inspection spot (−17, 5, 12), with an A2 grey board behind it; pick tray (0, 0, 20); good bin (17, 0, 13); defect bin (20, 0, −2); leader arm (62, 0, 32), outside the overhead view.
- Interactive 3D model (private artifact): https://claude.ai/artifact/Y9CNYAKLzTYTNgkGp4Xjgu (source ~/perfect-setup/index.html on Peter's laptop).

## 2026-12-05 02:50 — Defect inspector code (src/vision) pushed
- New package src/vision (commit 87201f6): `inspector.py` = `inspect(brick, inspection_frame, wrist_frame) -> "good"|"bad"` for Michal's classic hook (`inspector = "vision.inspector:inspect"`). PatchCore + YOLO11n-cls on OpenVINO, static 1x3x256x256, NPU with CPU fallback; must agree, uncertain -> bad. Logs runs/inspect/decisions.jsonl + heatmap JPEGs with per-model latency.
- Tools: collect.py (D415 camera lock + labelled burst capture), prepare.py (crop + recent-20% holdout; --sim adds Isaac renders to YOLO train only), train_patchcore.py (CPU fit, static export, direct-convert fallback), train_yolo.py (ultralytics -> OpenVINO), calibrate.py (threshold from held-out real crops + combined table), bench_inspect.py.
- Tests: 8 unit tests pass with stand-in OpenVINO models; end-to-end run in the add-classic MuJoCo sim works (crop box 87 px at 640x480 confirms brick is small at the current inspection point).
- Decision rule adapted from Ahmed-Berrada/brick-sorter (MIT). Root .gitignore now ignores /data /models /runs.
- Open: not yet run on the laptop (needs real photos); move inspection_xyz closer to the inspection D415; Zurich rule on reusing outside code unconfirmed.

## 2026-12-05 — Studio environment created; power and camera check
- Studio restarted after reboot (~/start_studio.sh). REST API at http://localhost:7860/api (OpenAPI at /api/openapi.json). Project "EWBN #3" (a8d6bf43-...).
- Both D415s now on USB 3 (5 Gb/s). Overhead D415 is added as a plain USB camera (colour only); table side D415 uses the RealSense driver.
- Motor voltage read: leader 5.3 V, follower 5.4 V on all motors -> follower still NOT on the 12 V brick. Temps 27-30 C.
- Follower torque disabled on request (all 6 motors Torque_Enable=0).
- Created environment "Brick sorting station" (f04e7e6c-...) via POST /api/projects/{id}/environments: follower teleoperated by leader, cameras table side + overhead + end effector.
- Not set yet: Hugging Face token, Modal training target.

## 2026-12-05 03:50 — Leader stiff in teleop: Studio stale port cache (arms swapped)
- Symptom: in Studio's recording view the leader arm was under torque and wouldn't move.
- Cause (Studio bug): RobotConnectionManager caches serial number -> /dev/ttyACM* at first scan and only rescans on a cache miss. The arms were replugged (ports swapped), so Studio opened the follower board 5B8E115559 as role=leader and drove the leader board as the follower (torque on).
- Fix: restart the Studio backend after any USB replug (kill the `bin/physicalai-studio serve` process, then `~/start_studio.sh` or just the backend part). After restart the log shows 5C93149332 role=leader; torque check: leader 0, follower 1.
- Also: environment must list only the follower, with the leader as its tele_operator (a session drives exactly one robot).

## 2026-12-05 03:55 — Studio bug log for the team
- New docs/STUDIO_BUGS.md: stale port cache swaps arms after replug; environment with the leader as a robot loads nothing; UI freezes on "Writing Calibration".
- CLAUDE.md (at Peter's request): short section pointing all agents to docs/STUDIO_BUGS.md and asking them to add new Studio bugs there.

## 2026-12-05 04:10 — Follower power fixed (7.5 V brick)
- Follower misbehaved in teleop at 5.4 V. Peter swapped power bricks; for a while the follower's motors didn't answer at all (no servo power: no reply on any ID or baud; USB board present, port free).
- Now on a 7.5 V brick: all 6 follower motors read 7.7 V, 27-28 C. Leader stays on 5 V (5.3-5.4 V). Studio wants >= 7 V for the follower.
- Ports unchanged (follower ACM0, leader ACM1), so no Studio restart needed; reload the environment in the UI.

## 2026-12-05 — Stable arm calibrations committed
- Added calibrations/stable/so101_follower.json and so101_leader.json (from Studio exports in ~/Downloads; leader = the "(new)" re-calibration) plus a README with restore commands. Follower file matches the one installed in the LeRobot cache.

## 2026-12-05 05:15 — Real station camera calibration (classic)
- Original `classic.calibrate --backend real` failure: local-station.toml still had example serials (`No device connected`), no follower calibration in the LeRobot cache, and a Studio teleop session holding the arm ports and cameras (frees them when the session closes).
- Calibrated with the follower motorised (torque on) instead of hand-posing: 36 wrist views over the whole board incl. far end, MuJoCo clearance/collision/no-go checks, start and end in the folded home pose.
- Fitted joint zero offsets (lift +7.0, elbow -5.3 deg incl. gravity sag) -> board agreement 7.1 mm, wrist 0.18 px.
- Base-frame camera positions: overview (0.509, 0.024, 0.424), inspection (0.280, 0.279, 0.103), wrist (-0.003, 0.052, -0.060) from the gripper.
- Files + scripts + raw views in calibrations/station/ (README explains use and re-running).

## 2026-12-05 06:45 — Camera check, colour fix (parked), switch to VLAs, Studio datasets
- Cameras: all three open (both D415s on USB 3.2, depth ~84% overhead / ~58% inspection; wrist USB2.0_CAM1 sharp, not overexposed). Studio finds cameras by serial, so changed /dev/video numbers don't matter. Overhead sees the taped brick area, the green and blue plates (the lilac plate is outside its view).
- Real table: Duplo 2x2 bricks pink, red, orange, yellow (several per colour). Plates: green = good, blue = bad (Peter). Tape rectangle marks the brick area; keep it.
- Classic colour matching (brightness-removed RGB) mixed up orange/red and pink/white table. Fix = hue + minimum saturation, per-item `hue_tol_deg` / `min_saturation`: on a real overhead frame 7/7 bricks and both plates found, no overlap; 18 classic tests pass. Parked on branch `peter/hue-colour-mask` (pushed, not merged) because Peter switched to VLAs.
- Plan (Peter): VLA-based, two models. **present** (pick a brick, hold it at the inspection camera; candidate ACT, fast) and **place** (VLA, instruction picks the plate). Rotate-and-inspect between them is a script + Anomalib, no demos.
- Created Studio datasets in project EWBN #3 / env "Brick sorting station": `present` (task `pick up a brick and present it to the camera`) and `place` (tasks `place the brick on the green plate` / `place the brick on the blue plate`, set per episode). Use these exact texts; a typo can be fixed with the episode Edit-task pencil.
- Research (Ricotta Pi, 2nd at Junction 2026): identical prompt wording matters most; ~60/20/20 present/place split; lock camera exposure/white balance; feed 2 cameras to the policy; Pi0.5 ~105 ms/chunk on iGPU.
- Still to do: Modal (`modal setup` as user intel, restart backend, Settings → Training Targets → Deploy and connect), HF token (Settings → General), gated licences for Pi0.5 (`lerobot/pi05_base`, `google/paligemma-3b-pt-224`). Studio's Run model offers CPU/iGPU only; NPU via OpenVINO PhysicalAI outside Studio.

## 2026-12-05 06:45 — SAGE recordings through Studio teleop
- `sage_record.py` (direct LeRobot loop, stable calibrations) ran but the follower did not track the leader like Studio's teleop (Peter). Studio's calibrations are identical to `calibrations/stable/`, so the difference is the control loop, not calibration. Its start check also refuses a >5-unit leader/follower mismatch.
- New `src/data-collect/sage_studio_record.py`: opens its own Studio runtime session over the backend websocket, loads the "Brick sorting station" arms only (no cameras), turns on Studio's teleop (100 Hz, 3 s grace ramp) and records follower state + commanded target at 50 Hz into the same SAGE files, plus `studio_stream.jsonl` (raw stream). Torque is not available from Studio (zeros). `--take-over` closes a UI session holding the arms. Run with Studio's Python: `~/physical-ai-studio/application/backend/.venv/bin/python src/data-collect/sage_studio_record.py --take-over --output src/data-collect/captures/sage --run NAME`. After it ends the follower keeps torque on (holds its pose).
- Captures (force-added despite `captures/` in .gitignore, so the sim machine can pull them): `captures/sage/real/so101/custom/pilot01-repeat01..03`, each 60 s at ~50 Hz, max gap ≤44 ms, median tracking error 0.4–3.3 units. Caveat: repeat 1 is a small reach, repeats 2–3 are near full-range sweeps, so they are three different motions, not true repeats.

## 2026-12-05 08:30 — VLA training pipeline: Studio data → Modal → real SO-101 (src/vla)
- New `src/vla/` (README explains every step): `prepare_dataset.py` (Studio dataset → cleaned LeRobot dataset: cameras renamed overhead/wrist/side, frames resized 1280x720 → 640x360 with the same function the robot runtime uses, leading idle trimmed, end hold capped at 1 s, episode filter, stats incl. quantiles), `modal_train.py` (lerobot-train 0.7.0 = Studio's version, GPU per policy: SmolVLA L40S 10k steps, Pi0.5 H100 3k steps bf16, ACT L40S 20k; dataset upload to volume vla-data, runs in vla-runs, `::fetch` pulls the checkpoint), `run_policy.py` (SO-101 + 3 cameras like Studio, `use_degrees=False` = Studio's normalized units, per-step joint cap 20, iGPU via torch XPU; `--replay` offline check, `--dry-run` no motion).
- Prepared `~/vla-data/present_v1` (local, not in git): 25 episodes, 13,206 frames (15,515 before trim), 369 MB.
- Verified on a 2-episode subset: exact Modal train command runs locally for ACT and SmolVLA; replay on XPU works (new chunk ~0.45 s for both); dry run on the real arm + cameras (no motion) works, and live resized frames match the training frames.
- Blocked on Peter: `modal setup` (no ~/.modal.toml yet); for Pi0.5 also an HF token with the PaliGemma licence as Modal secret `huggingface`.

## 2026-12-05 08:35 — SmolVLA training started on Modal
- Run `smolvla_present_v1_1205-0831` (Modal app physicalaihack-vla, L40S): smolvla_base fine-tune on present_v1 (13,206 frames), 10k steps, batch 64, checkpoints every 2,500. ~1 step/s → ~2 h 40 min; step 100 loss 0.345, 19.7 GB GPU memory.
- First launch failed: Modal image lacked `lerobot[training]` (datasets). Fixed, and the image build now import-checks lerobot-train + SmolVLA/Pi0.5/ACT so a missing dependency fails at build time, not on a paid GPU. Also `modal run` needs `::main` (docs fixed).
- Fetch when done: `uvx --from 'modal>=1.6.3,<2' modal run src/vla/modal_train.py::fetch --run-name smolvla_present_v1_1205-0831`.

## 2026-12-05 08:40 — ACT training started on Modal (parallel to SmolVLA)
- Run `act_present_v1_1205-0838` (L40S): ACT from scratch on present_v1, 3 cameras at 640x360, 20k steps, batch 32, checkpoints every 5,000. ~2.6 step/s → ~2 h; step 100 loss 9.08 (l1 0.70, kld 0.84), 15.8 GB GPU memory.
- Fetch when done: `uvx --from 'modal>=1.6.3,<2' modal run src/vla/modal_train.py::fetch --run-name act_present_v1_1205-0838`.

## 2026-12-05 09:00 — Pi0.5 started; all runs capped (Peter: "nothing better needed for now")
- Pi0.5 run `pi05_present_v1_1205-0853` (H100, bf16 + gradient checkpointing, batch 32, **1,500 steps**, single checkpoint at the end): 2.46 s/step, 45 GB GPU memory, step 100 loss 0.072 → done ~09:57 CET. HF token is in Modal secret `huggingface` (PaliGemma tokenizer is gated). An earlier 3,000-step Pi0.5 run (`pi05_present_v1_1205-0845`) was stopped at ~step 150.
- SmolVLA and ACT are stopped at step 5,000 by a watcher once checkpoint 005000 is on the vla-runs volume (`modal app stop -y`; without -y it aborts when non-interactive). ETAs: ACT ~09:10, SmolVLA ~10:05 CET. LR schedule was set for 10k/20k, so those are not fully decayed — fine for a first test.
- `fetch` now works for runs stopped early (vla_meta.json falls back to the launch-time copy at the volume root).

## 2026-12-05 09:20 — ACT done (5k steps), fetched, replay-checked
- `act_present_v1_1205-0838` stopped by the watcher at 09:16 right after checkpoint 005000 reached the volume. Local: `~/vla-runs/act_present_v1_1205-0838/checkpoints/005000/pretrained_model`.
- Offline replay on episode 0 (a training episode, so a sanity check only): open-loop MAE 3.3 normalized units (pan 1.6, lift 2.6, elbow 5.7, wrist flex 4.7, roll 1.5, gripper 3.7) vs ~33 for the untrained smoke model; iGPU 3 ms per step, ~1 s per new 100-action chunk.
- Still running: SmolVLA (step ~2.4k at 09:15, 1.17 step/s → 5k ~09:52), Pi0.5 1,500 steps (step ~490 → done ~09:57).

## 2026-12-05 10:10 — All three first models trained, fetched and replay-checked
| model | run | steps | train loss | replay MAE (ep 0) | iGPU per step / per new chunk |
|---|---|---|---|---|---|
| ACT | act_present_v1_1205-0838 | 5k (stopped) | — | 3.3 (full ep) | 3 ms / ~1.0 s (chunk 100) |
| SmolVLA | smolvla_present_v1_1205-0831 | 5k (stopped) | 0.038 | 2.0 (full ep) | 7 ms / ~1.9 s (chunk 50) |
| Pi0.5 | pi05_present_v1_1205-0853 | 1.5k | 0.009 | 6.1 (first 60 frames only) | 7 ms / ~1.5 s (chunk 50) |
- Models in `~/vla-runs/<run>/checkpoints/<step>/pretrained_model` (Pi0.5 9.4 GB, loads in 76 s). Replay is on a training episode: plumbing check, not generalization. All Modal apps stopped.
- Pi0.5 in PyTorch on XPU is usable (~1.5 s/chunk), much better than the 8 s CPU figure; OpenVINO export is optional for now.
- Next: dry run then real runs on the arm (`src/vla/run_policy.py --dry-run`, then without).

## 2026-12-05 10:30 — run_policy camera fix (dry runs failed to open cameras)
- Cause 1: after a USB replug, `/dev/v4l/by-id/*344223022170-video-index0` pointed at the D415 **depth** node (/dev/video4, Z16), not colour. Each D415 has two index-0 nodes (interface :1.0 depth, :1.3 colour) and udev links whichever registered last.
- Cause 2: with a bare /dev/videoN path, OpenCV's CAP_ANY picks the FFMPEG backend, which can't set width/height/fps, so LeRobot raised "failed to set capture_width".
- Fix (`src/vla/run_policy.py`): find each camera by USB serial in sysfs and pick the node that can capture YUYV/MJPG (VIDIOC_ENUM_FMT), and force the V4L2 backend. Verified: dry run with ACT, 90 steps in 3 s, none over budget; overhead/side/wrist frames correct and in colour.

## 2026-12-05 ~11:30: sort plan (state machine + priorities)
- Decided with Peter: a thin state machine around the policy (pure ML can't tell when a stage is done, and PatchCore's verdict must pick the place task). Same pattern as Ricotta Pi (Junction 2026, 2nd).
- Wrote `docs/SORT_PLAN.md`: status (policies trained on 25 present episodes, barely work), control loop states with exit and failure rules, device split (policy iGPU, PatchCore NPU, CPU supervisor), training via Modal → OpenVINO, and ordered priorities (replay check first, then more data).
- Visual reference page (private to Peter): https://claude.ai/artifact/GVbPWcU5j714uFYsrHCtbQ

## 2026-12-05 ~12:00: why the present policies fail: few data, but also messy data
- Pipeline: the replay on episode 0 (ACT MAE 3.3, SmolVLA 2.0) only shows the models load and read their inputs correctly. ACT rollout 10:17 (`~/vla-rollouts/first_working.mp4`) picks the yellow brick and presents it to the side camera, so plumbing and units are fine on the arm. No pipeline bug found.
- SmolVLA 5k and Pi0.5 1.5k rollouts reach the brick and nudge it but never close the gripper (18 s / 15 s of hovering).
- present_v1 (25 episodes, 13,206 frames) is small **and** inconsistent, so each mode has only ~5–10 demos:
  - Start pose not fixed: std lift 16, elbow 18, wrist flex 19, roll 28 normalized units; in ~8 episodes the arm starts already above a brick.
  - At least two different "present" end poses: arm reaching out with wrist up (elbow −60..−3, wrist flex 60–95) vs arm tucked with wrist down (elbow 40–70, wrist flex −28..23).
  - Episodes 20–24 start and end with wrist roll −56..−74; episodes 0–19 are near 0.
  - Duration 7.5–27.8 s, and the gripper opens only to ~22–35 in many episodes.
  - Scenes have 3–7 bricks; the rollout tests used 1–2.
- Recording guidance: home pose before every episode (`move_to_start.py`), one fixed present pose and roll, open the gripper wide, decisive single pass, vary only brick position/colour; also test on scenes like the training ones. Hold out 2–3 episodes for replay to measure generalization.

## 2026-12-05 ~11:30–12:15: inspection pose found, pick recorder with scripted reset (branch worktree-sort-data-diagnosis)
- Decided with Peter: the policy learns only "pick up a brick" (ends lifted, held still); the move to the inspection camera is a scripted glide to a fixed pose. Recordings must end up in Studio (import).
- `src/vla/inspect_pose.py` (teleop probe) → inspection pose in `src/vla/poses.json`: brick ~16 cm from the inspection D415, inside a plain-wall crop (420,30,440), 190–230 px through a roll sweep −98..−4. Peter wants it a bit closer next time.
- `src/vla/record_pick.py`: both arms glide to the leader's folded rest pose before each episode (a raised home made the leader drop), teleop, automatic keep when the gripper closes on a brick + lift + 1 s still (checked offline on the test episodes), unrecorded put-back phase, 1280x720 storage like Studio.
- Leader torque was found ON at ~11:30 (cause unknown) and switched off.
- Stopped at Peter's request before the first real episode. Full handoff: `docs/PICK_RECORDING_HANDOFF.md`.

## 2026-12-05 ~12:15: Studio import tested; inspection pose kept
- Inspection pose: decided not to move it closer. In sweep_02 the brick drifts ~60 px and is only ~36 px from the crop's right edge; 2–3 cm closer (+~20 %) would likely clip it, and sharpness already dips in some views. Better: tighten the crop in software (~340 px square around the sweep's brick box x 551–824, y 162–403) to make the brick fill more of the PatchCore image. Not changed yet.
- Studio import test (API prepare → upload → finalize) with `~/vla-recordings/pick_v1` (2 test episodes, 640x360) into EWBN #3 as dataset `pick_import_test` (id e0dafe74-d631-4281-9d59-087e5753c1d9, environment f04e7e6c…). Job completed with no issues: 3 cameras with Studio names, SO101_Follower 6 joints, task "pick up a brick", 2 episodes (651 + 892 frames), videos served. So record_pick.py's format imports fine. Test dataset to be deleted after the real import.
- Episode thumbnail endpoint returns "not found" for every dataset (also `present`): the running Studio build doesn't have it yet; not an import problem.

## 2026-12-05 ~12:40: plan changed: learned pick, scripted inspect + place, full cycle while recording
- Peter moved the cameras. Recheck: overhead and wrist OK (overhead sees the tape area + both plates); inspection D415 moved (~130 px right, ~70 px down, plates bigger), crop still plain wall → `inspect` pose must be re-probed, plus new poses over the green (good) and blue (defect) plates.
- Decided with Peter: only the pick is learned (ACT can't choose between two plates since it ignores the task text); inspect and place are scripted. Recording runs the whole cycle: pick (recorded) → lift, glide to inspect, roll sweep saving crops (good) → glide to green plate, open → reset. Plates fill up like at runtime. Extra demos: ~10 recovery grasps; with 2 bricks pick the closer one.
- No defect bricks yet: PatchCore learns only good bricks and flags what differs from them.

## 2026-12-05 ~13:00–13:30: poses re-found, full-cycle recorder
- `inspect_pose.py --full --views 12`: sweep the whole calibrated roll range −98..98 (~330°, 12 views). New `inspect` pose (probe2 sweep_02): brick 211–260 px, ~13–15 cm, inside the plain-wall crop in all 12 views; from ~+100° the wrist camera board shows beside the brick (not over it).
- New poses in `src/vla/poses.json`: `place_good` (green plate) and `place_defect` (blue plate), brick ~4 cm above the rim.
- `record_pick.py` now runs the whole cycle by default: reset → WAIT (brick on the table by hand, space = GO) → recorded pick (auto keep) → leader locked → scripted raise, glide to inspect, 12-view roll sweep saving side-camera frames + plain-wall crops to `~/vla-recordings/pick_inspect/ep_NNNNNN/` (meta.json with label), glide over the plate (green; `b` = defect → blue), open to 45, up → reset. `--pick-only` keeps the old loop. A stop during the scripted part parks the locked leader at home before its torque goes off. Checked on a fake robot only; not yet on the arms.

## 2026-12-05 ~13:10: Success prediction for the pick pipeline (OpenCV box + ACT/SmolVLA on real + Isaac Sim data)
- Read main (SORT_PLAN, PICK_RECORDING_HANDOFF, src/vla, src/vision, src/data-collect) and scored the plan on the 4 x 25 rubric. Rough forecast: task success 8-14, Intel integration 12-18, efficiency 10-17, creativity/presentation 14-19 (about 45-65 of 100); scripted place + OpenVINO export lift the low end most.
- Sim/real mismatches found in code, to fix before mixing data: (1) sim actions use nominal workshop joint ranges (`so101_joints.normalized`), real uses the follower calibration (spans differ 2-20 %, e.g. gripper 110 vs 131.5 deg, and different zero points), so the same pose gets different numbers; (2) sim pick episodes end at the inspection point ("Bring the X brick to the inspection point."), real pick ends lifted ("pick up a brick"); (3) sim RGB 640x480 (4:3) vs real 640x360 (16:9); (4) sim camera names side_rgb/overhead_rgb/wrist_rgb vs real overhead/wrist/side.
- Nothing in the VLA path uses an OpenCV bounding box today; colour+depth detection lives in src/classic (hue fix parked on peter/hue-colour-mask).
- Recommendation: ACT-only for the pick (SmolVLA 1.9 s/chunk and never closed the gripper), real-only baseline first, sim mix only as an A/B after a unit check; scripted place; OpenCV box for the empty-table check and a scripted fallback; OpenVINO-export ACT.
- Open: clarifying questions sent to Peter (what the box feeds, policy vs scripted place, episode counts real/sim).

## 2026-12-05 ~13:25: Creativity/presentation add-ons researched
- No public data on how creativity was scored at Junction or similar SO-101 hacks (only 2nd place Ricotta Pi is public; AMD/Seeed recaps only say "polished demos, innovation, practical relevance"). Ranking is an inference from the Zurich rubric wording ("original ideas beyond the baseline, product presentation").
- Ranked add-ons: (1) "judge makes a defect" live challenge (PatchCore trained on good bricks only, so it catches defects it never saw); (2) live QC dashboard: camera + PatchCore heatmap + verdict + ms and mJ per brick per device; (3) self-recovery: re-grasp when the grip is empty or a judge pulls the brick; (4) live digital twin mirror (MuJoCo/Isaac); (5) product framing + per-brick quality report from the JSONL log. Skip voice/LLM agents.

## 2026-12-05 ~13:45: place is learned too (Peter), one task per plate
- Peter: the place needs a policy (VLA) with each plate as its own task. `record_pick.py` cycle is now: reset → WAIT (brick by hand) → pick (recorded, `~/vla-recordings/pick`) → scripted raise + inspect sweep (12 views → `pick_inspect/`) → back to `inspect` → leader glides onto the follower, Peter holds it + space → place (recorded, `~/vla-recordings/place`, task "place the brick on the green plate" / "... blue plate", alternating so both get the same count; `b` during the sweep = defect → blue) → auto keep (PlaceJudge: moved, gripper opened ≥27, still 1 s) → reset. Fake-robot tested; not yet on the arms.
- Note for training: ACT ignores the task text, so for ACT train one model per plate (split by task); SmolVLA/Pi0.5 can take both tasks in one model.

## 2026-12-05 ~13:50: handoff saved, starting the first real cycle
- Rewrote `docs/PICK_RECORDING_HANDOFF.md` (copy `~/RESUME_PICK_RECORDING.md`) for the full cycle: decisions, tools, poses, data, Studio import API, state, next actions. Starting `record_pick.py` on the arms.

## 2026-12-05 ~13:45: Demo protocol for creativity points (doc)
- Doc: https://claude.ai/artifact/WfZ359ZmfMznoEZwbHiiFP (private to Peter). 5-minute run of show built around two judge-driven moments: judge marks a brick (PatchCore trained on good bricks only catches it) and judge pulls the brick from the gripper (EMPTY path retries). Dashboard shows heatmap, verdict, ms per step per device, mJ per brick.
- Build list with cut-offs before the Sat 23:59 freeze: defect-kit test, EMPTY path, dashboard, per-brick report, optional digital twin, recorded backup run. Skip voice/LLM agents.
- Based on the organisers' rubric (docs/ERH2026_SETUP.md: "beyond the baseline", "evidence, not claims") and two hackathon-judge write-ups; no public creativity scoring from Junction exists.

## 2026-12-05 ~13:50: Demo protocol tuned for the Intel engineer judges
- Doc https://claude.ai/artifact/WfZ359ZmfMznoEZwbHiiFP: new section "Made for Intel engineers" (their tools named on screen, model-to-engine reasons, RAPL-measured p50/p99 + mJ, correct OpenVINO use, before/after PyTorch vs OpenVINO, Studio bugs filed as GitHub issues); new live moment: one key moves PatchCore NPU <-> CPU while sorting and the power numbers jump/drop. Keep NVIDIA-side tools (Isaac Sim, Modal) to one line; say plainly Robotics AI Suite isn't used yet.

## 2026-12-05 ~13:55: Pitch deck draft in Canva
- 6 slides (title, problem, Intel stack end to end, live demo moments, measured numbers with XX placeholders, learned/next): https://canva.link/rwc9pvdvg20dwir. Plain editorial style (off-white, one blue accent, photo frames for our own robot photos), no AI imagery. Fill XX after the OpenVINO benchmarks; fix typo "RAPl" -> "RAPL".

## 2026-12-05 ~13:55: Camera check before recording (Studio checked, new camera_check.py)
- Studio (EWBN #3, env "Brick sorting station"): all 3 cameras stream the right view at 1280×720 through Studio's own camera websocket (its USB cameras match by serial; the stored /dev/video index is stale but only used for camera settings). Arms: Studio's last connect (12:18) opened the follower 5B8E115559 as role=leader again (STUDIO_BUGS #1): restart the Studio backend before any Studio teleop/recording. Doesn't affect record_pick.py (finds arms and cameras by serial).
- New `src/vla/camera_check.py`: resolution, fps, frozen, exposure, sharpness and camera-moved vs a saved reference, inspection crop plain, Studio warnings; contact sheet in runs/camera_check/. Caught all faked faults (30 px shift, covered lens, blur, object in the crop). Reference saved 13:50. `record_pick.py` runs it at startup and re-checks the frames on every GO (`g` = go anyway). `run_policy.camera_configs()` split out of `make_robot()` so both open the cameras the same way.

## 2026-12-05 13:55 CET: camera/recording checks 1-5
- Checked Peter's 12:43 request against Studio datasets `present` (25 eps) and `place` (4 eps) in project EWBN #3.
- 1 cameras PASS (overhead D415 243622063627 = ASIC 344223022170 on /dev/video8 colour; side 243722061698 RealSense colour; wrist USB2.0_CAM1 /dev/video16; Studio stored indices stale but resolves by serial). 2 frame counts/timestamps PASS. 3 names PASS. 4 exposure/WB FAIL (all auto, nothing locked; not changed mid-dataset). 5 PARTIAL (`present` home pose inconsistent; eps 0,10,13,16,22 suspect).
- Full results: AGENTS/Peter/20261205-125223-to-all.md. Step 6 (Studio import + tiny ACT on Modal) not done.

## 2026-12-05 ~14:10 CET: Camera exposure / white balance locked (fixes check 4)
- New `src/vla/lock_cameras.sh` (v4l2-ctl; finds each colour node by USB serial; `--auto` reverts). Values measured to match the auto picture under the room's 50 Hz fluorescent light (light is stable): overhead D415 exp 20 ms / gain 8 / WB 3800 K; inspection D415 20 ms / 16 / 4000 K; wrist cam exp 10 ms / gain 0, WB left auto (its manual WB is green at every temperature), dynamic framerate off. Mains set to 50 Hz.
- Lost on replug/reboot: re-run with no Studio session open. Studio and record_pick.py never set exposure, so the lock holds while recording (checked: stays after reopen). Datasets recorded before this were on auto.

## 2026-12-05 ~14:15 CET: Rival teams scan + 3 differentiating ideas
- Public sources found 2 Zurich teams with repos pushed this weekend: RobotX (github.com/Camedpc/RobotX-intel-physical-ai-hackathon: Anomalib + Studio policy ACT/SmolVLA/Pi0.5 + OpenVINO, no code yet at 13:46) and shalemaro (github.com/leonardoAB1/erh-hackathon-shalemaro: 3 cams, Anomalib → policy select → ACT, NPU/GPU/CPU split). Both are the baseline pipeline, like ours. Nothing on Luma/LinkedIn/X naming teams. Peter reports a third team doing an industrial dropper/box (pill-style) sorter. A non-event repo (rahulpatil0512, voice LLM pill sorter on SO-101) shows the pill/voice angle exists elsewhere.
- RobotX's copy of Intel's brief stresses: defect output as a structured signal to the policy, "rules revealed at kickoff", and CPU/GPU/NPU device choice per workload.
- Ideas proposed (all reuse train_patchcore.py, inspector.decide band, collect_sweep/12-view sweep): (1) live new-part onboarding: judge brings an unseen good part, ~10 sweeps, PatchCore refit on the laptop + OpenVINO NPU compile, sorting resumes (~3-4 h); (2) look-again active inspection: stop the sweep when confident, extra views only in the uncertain band, report avg views + ms per brick vs fixed 12 (~2-3 h); (3) quality-grade dial: score → A/B/reject with a live threshold slider (~1 h).
- Open: (1) depends on Mike's PatchCore being trained; time the CPU refit (~5 min per script docstring) and NPU compile before promising it live.

## 2026-12-05 ~16:55 CET: Success factors for the SmolVLA run (53 pick / 51 place eps)
- Ranked failure variables from repo state (DAVID record of work, STUDIO_BUGS, vision README). Biggest: (1) train/run mismatch (camera names, 640x360 downscale, dropped cameras, task text "pick up a brick", calibration file) must be identical at run time; (2) too few training steps (aim ~20k, check the gripper closes on a held-out episode before arm time); (3) learned place with ~25 eps per plate is riskier than a scripted place; (4) single-view inspection: Brick Inspection Cell caught 7/26 marks with 1 view vs 24/26 with 3; (5) SmolVLA ~1.9 s per chunk, so run chunks async.
- Advice: ACT on the same data in parallel as a backup, scripted place as fallback, 3 inspection views, 10-trial test at 3 covered + 1 uncovered spot, then freeze.

## 2026-12-05 ~18:30 CET: Live results dashboard (src/dashboard)
- New `src/dashboard/` (stdlib only, offline): `python src/dashboard/server.py` → http://localhost:8765. Dark Intel-blue UI: live camera, PatchCore verdict + heatmap + decision flow, 7-state control loop lit up with engine per state, KPIs (sorted, accuracy, median cycle, inspection ms, J per brick, retries/re-inspections), PatchCore p50/p99/mJ per CPU/iGPU/NPU, live RAPL power, anomaly-score chart, plate counts.
- Mock mode until real files exist (orange MOCK badge); keys 1/2/3 rehearse the PatchCore device switch. Live mode reads runs/inspect/decisions.jsonl, runs/telemetry-*.csv, runs/bench/bench-*.json and new runs/dashboard/events.jsonl + live.jpg via `dashboard.emit` (state/brick/log/frame). INTERFACES.md updated.
- Checked: mock and a faked live run render without console errors; /runs/ only serves images under runs/dashboard and runs/inspect.
- Open: sort_cycle.py must call emit.state/brick/frame; live device switching is mock-only.

## 2026-12-05 ~18:35 CET: Dashboard restyled (Peter's ask: white, Intel blue, professional)
- src/dashboard/index.html: white panels on light grey, solid Intel-blue (#0068B5) header bar, flat (no glows/gradients), monospace figures, sentence-case labels. Mock demo video + screenshot in project files (dashboard/).

## 2026-12-05 ~19:05 CET: Dashboard on GitHub + Isaac Sim twin
- Static copy in docs/dashboard/ (mock session runs in the browser, no server; `python src/dashboard/build_static.py` to rebuild). Needs GitHub Pages on (owner: Settings → Pages → main, /docs) → https://dcarvalh.github.io/physicalAIhack/dashboard/. Claude can't enable Pages (not admin, API blocked).
- Isaac Sim picture-in-picture in the camera panel: live `emit.sim_frame()` → newest docs/videos/isaac*.mp4 (new `src/dashboard/sim_video.py EPISODE.h5`) → reference render (old sim look, from camera-views.jpg). Open: no current Isaac episode video in the repo yet (Michal's captures).

## 2026-12-05 ~19:30 CET: OpenVINO export on Mac, run on the Intel laptop
- Studio can import only its own policy packages (exports/<backend>/manifest.json, format policy_package, policy act/smolvla/pi05/...): `physicalai-studio models import-dir` / `hf model import` (Studio main of 4 Dec; check `models --help` on the laptop). PatchCore/YOLO can't go into Studio; they run via src/vision/inspector.py in sort_cycle.py.
- Policies need no Mac work: Studio's Modal jobs export OpenVINO to the laptop; sort_cycle.py loads the export folder directly.
- New docs/OPENVINO_MAC_TO_LAPTOP.md (Mac PatchCore/YOLO steps, version pinning, laptop NPU check + recalibrate + bench) and src/vision/check_ir.py (static 1x3x256x256, FP16, IR version vs laptop, one inference; tested on a stand-in IR with OpenVINO 2026.5 only).
- Open: laptop OpenVINO/Anomalib versions not known yet; nothing run on a real PatchCore IR.

## 2026-12-05 ~19:45 CET: 3D digital twin in the dashboard
- Camera panel now switches Camera / 3D twin / Isaac Sim (other view picture-in-picture). 3D twin = SO-101 MuJoCo model (so101_new_calib.xml) decimated and packed by new `src/dashboard/build_twin.py` (1.7 MB), drawn with vendored three.js r170 (offline), white arm, plates placed by FK of poses.json place poses, inspection camera, brick in gripper while carrying.
- Live joints: new `emit.joints()` → runs/dashboard/joints.json; added one call in `src/vla/sort_cycle.py` Arm.state() (Mike's file, told him). Without a feed it animates poses.json by state. Mapping normalized → model joint range is approximate.
- Static GitHub copy (docs/dashboard) includes it. Checked headless (SwiftShader WebGL): no errors, renders in mock, Pages-style static and live-joint modes.
- Review notes: sort_cycle's emit.brick has no truth → accuracy tile stays empty unless truth is passed; Isaac view still the old reference render; energy per brick needs telemetry.py running.

## 2026-12-05 ~20:05 CET: Voice feedback for the sort loop (creativity points)
- New src/voice/: `narrator.py` (own process, only reads runs/dashboard/events.jsonl + runs/inspect/decisions.jsonl, so it can't stall the arm), `phrases.py` (calm "factory supervisor" lines + witty ones: "Nice try. Defect detected.", "Hey, I was holding that. Retrying."), `ov_tts.py` (Kokoro-82M int8 ONNX run on OpenVINO), `render_clips.py` (57 pre-rendered WAVs in src/voice/clips/bm_george, 4.4 MB, + chime/buzz/tick/boot earcons).
- `sort_master.py --voice` starts it (small edit in David's file). Demo without robot: `python3 src/voice/narrator.py --demo`. Mute: `--mute` or `touch runs/voice/MUTE`. No spam: 1 playing + 2 waiting, verdicts win, stale dropped, 4 s repeat cooldown; retry inferred from a repeated PRESENT for the same brick.
- OpenVINO vs onnxruntime (cloud 4-core CPU): 0.68 s vs 3.25 s per 3 s sentence; 57 clips in 28 s (RTF 0.31). Must compile with INFERENCE_PRECISION_HINT=f32: bf16/f16 loses the pitch harmonics (hoarse voice, seen on spectrograms).
- Open: not yet heard on the laptop speakers; iGPU/NPU TTS timings not measured; Whisper push-to-talk not built.

## 2026-12-05 ~20:15 CET: Dashboard frame rate + defect snapshots
- Low FPS cause: David's CameraFeed wrote live.jpg at 4 Hz and the page re-fetched it only on each 2 Hz state update. Now CameraFeed 15 fps (emit.py every_s=1/15; ~2 ms/frame off-loop per David's measurement) and server.py streams new frames as MJPEG (/stream/live.mjpg; tested 45 frames in 3 s).
- Defects: "Defects caught" filmstrip (last 3 PatchCore bad decisions + count, click to pin); a new defect is held on the Inspection panel for 12 s with a red flash. Images = runs/inspect heatmaps (saved on disk). Tested live with fake decisions: defect stays after a later good view.

## 2026-12-05 ~20:40 CET: SmolVLA for pick + place (judges' preference), compression plan
- Peter: judges find SmolVLA more impressive than ACT → SmolVLA for both, ACT backup only.
- Compression = Studio "Optimize to INT8" (POST /api/models/{id}/optimize, NNCF INT8_SYM weight-only, `int8` variant beside FP16). Check vs FP16 with check_studio_export.py before arm use; no full INT8. iGPU FP16 explicit device, async chunks (~1.9 s/chunk measured earlier). Section added to docs/OPENVINO_MAC_TO_LAPTOP.md.
- Open: INT8 variant not yet made or measured; variants/int8 path unverified on the laptop.

## 2026-12-05 ~21:35 CET: Recorded demos as PatchCore photos (thread "Extract brick frames for PatchCore")
- New `src/vision/from_recordings.py` (read only, no arm or camera): takes side-D415 photos of the brick held at the `inspect` pose from `~/vla-recordings/pick_inspect` (record_pick's view per kept pick, label from meta.json) and from the first still frames of `~/vla-recordings/place` (LeRobot, "table side camera"; arm within 4 units of `inspect`, gripper 14-26, still, brick in crop, not blurry; green-plate demos only unless `--blue-as-good`). Writes full 1280x720 frames to data/raw_rec/{good,marked}/ named `0rec_<src>_e<ep>_f<frame>_roll<roll>.png`, plus report.json (counts per colour / nearest sort_cycle view / reject reason) and contact_sheet.jpg. The `0rec_` prefix keeps vision.prepare's holdout on real collect_sweep photos.
- Run on the laptop: `PYTHONPATH=src ~/physical-ai-studio/application/backend/.venv/bin/python -m vision.from_recordings`.
- Tested end to end on a fake pick_inspect + LeRobot 0.7.0 place dataset (blurry, empty and blue-plate cases rejected; vision.prepare reads the output). Not yet run on the real recordings.
- Verdict: first test only. All recorded views are at one wrist roll (-52.6, ~34 deg from the nearest of sort_cycle's 4 views at -98/-33/33/98), ~1 view per pick (~53, plus near-duplicate place frames), one face per brick; place frames are decoded video (softer). Final model needs collect_sweep at the 4 run angles; frames sort_cycle saves in its run folder `frames/` also match exactly.

## 2026-12-05 ~21:45 CET: Photo quality check for PatchCore data
- Peter: collect lots of inspection photos and check their quality. Decided: keep `vision.collect_sweep` (same pose, sag fix, camera lock, crop as sort_cycle) and run it with `--views 4` so photos sit exactly on sort_cycle's 4 angles (-98/-33/33/98). Its default 12 is the old sweep setting; the 12-view photos stay fine for the shared model.
- New `src/vision/qc_photos.py` (read only; `--move-bad` moves flagged to data/raw_rejected/, reversible): flags no brick / brick cut by crop, brick in an empty photo, blurry (edge steepness / contrast < 0.7x median per angle), lighting (wall colour > 12 grey levels from the median), brick hidden (area < 0.5x median per angle), pose off (> 3 units, from collect_sweep.jsonl), byte duplicates. Writes data/raw/qc/report.md (pass counts per colour x angle) + contact sheet per angle.
- Same blur metric now in from_recordings.py (the earlier detail ratio scored blur higher than sharp on noisy frames).
- Tested on 40 fake photos with one planted fault of each kind: all 7 caught, no false flags. Not yet run on real photos.
- Run: `PYTHONPATH=src python3 -m vision.qc_photos` on the laptop after collecting.

## 2026-12-05 ~21:50 CET: To-do for the robot laptop: PatchCore photos at the 4 run angles
- New docs/TODO_LAPTOP_PATCHCORE_PHOTOS.md: back up models/patchcore, collect_sweep --views 4 (good ~14 bricks x 4 grips, marked ~20 grips, empty 3), qc_photos (+ --move-bad), prepare, train_patchcore, calibrate, bench, dry + hand-pick test, report counts/threshold/latency to Peter. Message sent to all.

## 2026-12-05 ~22:07 CET: PatchCore data decision
- Peter decided: train old 12-view + new 4-view collect_sweep photos together in data/raw; leave the recorded pick_inspect views out (auto exposure, possibly unlabelled defect bricks in "good", wrong angle). docs/TODO_LAPTOP_PATCHCORE_PHOTOS.md updated; message sent to all.

## 2026-12-05 ~22:15 CET: Rubric audit, efficiency first (thread "Find rubric gaps, focus on efficiency")
- New docs/RUBRIC_AUDIT_20261205.md. Estimated now: task success 12, Intel integration 18, efficiency 8, presentation 17 (of 25).
- Efficiency gaps: no power/temp from a real run (telemetry.py/bench.py not in repo, not started by sort_master), no per-device ms+mJ for our own models (only ResNet-50), no before/after table, synchronous policy (arm stalls ~105 ms per chunk), INT8 SmolVLA not made. Compute ≈ 8% of a 70.7 s cycle.
- Top tasks: telemetry in every run (1 h), before/after bench on SmolVLA + PatchCore (1.5 h), async chunk prefetch (1.5 h, Mike's file), INT8 weight-only via Studio (1.5 h), 10-min thermal soak (0.5 h), efficiency slide (0.5 h).
- Open: Peter to pick which tasks to start.

## 2026-12-05 ~22:35 CET: Efficiency measurement kit (thread "Find rubric gaps, focus on efficiency")
- New src/metrics/: telemetry.py + bench.py (moved from project files into the repo) and bench_models.py: SmolVLA pick/place FP16 + INT8 variant on CPU/iGPU (loop inputs: 2 × 1280×720 frames), PatchCore CPU/GPU/NPU, policy-iGPU + PatchCore-NPU concurrent, 10-min thermal soak; p50/p99 ms, net-of-idle mJ (RAPL package), temp, throttles; writes runs/bench/*.json (dashboard reads PatchCore rows) + markdown tables.
- sort_master.py: --real starts telemetry (nice 10, stopped at end; --no-telemetry), new "power counters" check (RAPL readable).
- Tested in the cloud on CPU with a stand-in PatchCore IR and a fake InferenceModel (no GPU/NPU/RAPL there): all 4 parts run, JSON/CSV/markdown written. Not yet run on the laptop.
- New docs/TODO_LAPTOP_EFFICIENCY.md for the robot laptop (~45 min, arm idle, after the PatchCore retrain): RAPL chmod, Studio INT8 optimize, INT8 vs FP16 accuracy, bench, soak, commit to docs/efficiency_20261205/.

## 2026-12-05 ~22:45 CET: Efficiency code round 2 (thread "Find rubric gaps, focus on efficiency")
- vision/inspector.py: 2 warm-up PatchCore inferences at load (first loop view was 138–149 ms vs ~62 ms). 12/12 vision tests pass.
- Dashboard: "Inference by device" panel now also shows SmolVLA pick per device (FP16/INT8, × faster than PyTorch ~1500 ms), compute share of the cycle (from runs/sort/*/cycles.jsonl: MVP run = 5%, 3.9 s of 71 s per brick), concurrent iGPU+NPU and soak lines (from runs/bench/models-*.json). Checked in mock and live with Playwright, no JS errors.
- sort_cycle.py (Mike's, announced): opt-in `--async-chunks` (`--async-lead 5`): next chunk predicted on a worker thread from the obs 5 ticks before the chunk ends, first 5 actions of the new chunk skipped. Logs stall_ms + late_ticks per phase in cycles.jsonl. Fake test: stall 105 → 0 ms, 120 steps 4.52 → 4.10 s, actions stay continuous. Sync path unchanged. Not run on the arm.
- TODO_LAPTOP_EFFICIENCY.md step 7: A/B real runs with and without --async-chunks.

## 2026-12-05 ~22:55 CET: Review pass of tonight's efficiency work
- Fixed: dashboard J per brick only looked at the last 120 s of telemetry, so every brick but the latest showed "–" on 50–93 s cycles; now uses the whole CSV (test: 3 bricks 100 s apart → 950/1000/1000 J, before: None/None/1000).
- Changed: SmolVLA "× faster" now compares with our own measured CPU FP16 run instead of the unmeasured ~1.5 s PyTorch figure (that one is shown only as text, marked not re-measured). Honest numbers for Intel judges.
- Audit doc: compute share corrected to the 3-brick average (5%, 3.9 s of 71 s).
- Reviewed and kept: async alignment (obs taken after the send, lead actions skipped, main thread owns the bus), sync path unchanged, bench idle subtraction, telemetry start/stop in sort_master.

## 2026-12-05 ~22:55 CET: Test kit complete + rubric re-review
- bench_models soak now reports critical temperature (coretemp temp1_crit / x86_pkg_temp critical trip) and thermal headroom; dashboard soak line shows it.
- TODO_LAPTOP_EFFICIENCY.md: rubric → step → number table, step 0 smoke test (1 min), step 8 optional robustness run (6 bricks, 2 with clutter).
- RUBRIC_AUDIT re-review: after the laptop run efficiency ~17–19, integration ~20; task success (12) becomes the weakest: SORT_PLAN 3 + robustness run next.

## 2026-12-05 ~23:05 CET: Efficiency page on the dashboard
- New http://localhost:8765/efficiency (src/dashboard/efficiency.html + /api/efficiency in server.py; header link "Efficiency →"): 6 KPIs (policy ms iGPU, PatchCore ms+mJ NPU, J/brick + Wh per 1,000, bricks/h, thermal headroom, inference share), engine-per-workload table with reasons + concurrent line, SmolVLA FP16/INT8 per device, PatchCore ms/mJ bars, time budget per brick, sync vs async runs, 10-min soak chart, product cost table.
- Data: runs/bench/models-*.json, runs/sort/*/cycles.jsonl, telemetry CSV; MOCK badge until they exist. Checked with Playwright in mock and live (partial data), no JS errors. Screenshot: /mnt/project-files/dashboard/efficiency_page_mock_2026-12-05.png.

## 2026-12-05 ~23:55 CET: Rubric-optimized pitch plan (thread "Plan a rubric-optimized pitch")
- Doc https://claude.ai/artifact/G9vDzyNemkRh1iZBWUKB6V: stack review, Intel's 7-step ERH2026 guide vs what we did, design decisions with reasons, rubric map, 5 pitch layouts scored, layout-E deck + 4-min run of show, Canva fixes, additions before 14:00, Q&A prep, open questions.
- Layout scores (est., if tonight's bench lands): A story deck 56, B protocol walkthrough 63, C rubric scorecard 62, D demo-only 66, E live run on Intel's protocol 72 (recommended).
- Top additions: bench + soak overnight (+6-9 eff), 10-brick robustness run with --end-on-event (+2-3 task), backup video, deck with real photos (current Canva draft uses generated images and says ACT), terminal PatchCore CPU/GPU/NPU bench as the live device proof.
- Open: Robotics AI Suite claim unverified (repo calibration = own ChArUco + MuJoCo scripts); demo inside 4 min or not; YOLO in loop or not.

## 2026-12-06 ~04:10 CET: Efficiency results turned into before/after + slide numbers
- Laptop results (David's agent, 01:05–01:22) in docs/efficiency_20261205/. New BEFORE_AFTER.md: SmolVLA iGPU FP16 64 ms / 1.73 J vs CPU 1,867 ms / 33.4 J (29×, 19×); INT8 55 ms, 463 MB, accuracy = FP16; PatchCore NPU 29 ms / 111 mJ vs CPU 1,105 mJ (10×); soak 19.6 W, max 84 °C of 100, 0 throttles; inference 5 % of cycle. 4 slide lines.
- Dashboard fixes: pick the newest bench file that has policy rows (the soak-only file hid them), 'openvino_int8' → INT8, concurrent text now data-driven (contention shown honestly), placement row shows deployed FP16. Checked with the real JSON in Playwright, no JS errors.
- Missing: J per brick (needs a real run with telemetry), arm A/B + robustness + backup video.

## 2026-12-06 ~04:15 CET: Efficiency page complete with real data; slide images
- /efficiency now has a before→after strip (PyTorch→OV ~23× not re-measured, CPU→iGPU 29×, CPU→NPU 10× energy, FP16→INT8 1.8× smaller, sync→async pending), all auto-filled from runs/bench + runs/sort. Rendered with the real laptop JSON, no JS errors.
- 8 slide PNGs (2×): /mnt/project-files/pitch/efficiency/ (full page, KPIs, chain, SmolVLA, PatchCore, soak, placement, time budget).
- Overnight on main: pi0.5 full loop 3/3, cycles 42–44 s, chunks 230–240 ms sync (use --async-lead 9 if it becomes the demo policy); new PatchCore v5 research (11/11 defects, 2/20 good rejected, not in loop).
- Pending: J per brick (real run telemetry), async/end-on-event A/B, robustness, backup video.

## 2026-12-06 ~04:15 CET: Pi0.5 as the main policy (Peter)
- Peter: demo will mainly use Pi0.5. All efficiency numbers so far are SmolVLA. Pi0.5: 6.1 GB FP16, ~185 ms/chunk solo, 230–240 ms in the loop (sync), run via sort_master `-- --pick-model ~/vla-models/pi05_pick_2cam_v1/... --place-model ...`.
- f93facd: bench_models names rows by family from the manifest (pi05_/smolvla_); dashboard reads runs/sort*/ (Pi0.5 runs live in runs/sort_pi05/, were invisible before).
- Sent to the laptop: INT8 Pi0.5 via the NNCF hook, INT8 accuracy, bench + soak for Pi0.5 (RESULTS_PI05.md/SOAK_PI05.md), real runs with --async-chunks --async-lead 9 + --end-on-event, telemetry copied.

## 2026-12-06 ~04:25 CET: OpenVINO extras for the Intel-integration score
- New src/metrics/ov_benchmark_app.py: runs OpenVINO's own benchmark_app (latency hint, static shape, f32 on GPU for PatchCore) per device, parses median/avg/min/max (us → ms), writes JSON + markdown with the exact commands. Tested on CPU with a stand-in IR.
- bench_models `--only compile`: policy IR compile on the iGPU cold vs from CACHE_DIR (start-up cost; Pi0.5 ~8 s today). Tested on CPU.
- TODO_LAPTOP_EFFICIENCY step 9: run both + paste PatchCore in-loop latency breakdown (62 vs 29 ms).

## 2026-12-06 ~04:25 CET: Plan while the new pick model trains
- New docs/PLAN_WHILE_PICK_TRAINS.md: Phase A no-arm Pi0.5 INT8/accuracy/bench/soak/step 9 (~75 min, +7), Phase B arm with --hand-pick (Pi0.5 place sync vs async+end-on-event, INT8 place, PatchCore breakdown; ~40 min, +4), Phase C cloud (PPP fix, dashboard/slides), Phase D when the pick model lands (check, runs, robustness, video, freeze ~12:30). Key point: same-architecture retrain = same latency/energy, so benchmark now with the current Pi0.5 pick.

## 2026-12-06 ~04:35 CET: Plan v2 + runners
- docs/PLAN_WHILE_PICK_TRAINS.md v2: measurement rules (conditions, p50/p99, idle-subtracted RAPL, model+time labels, repeat if >10 %, keep/drop rules fixed before runs), timeline to 14:00, phases A–D, failure table, demo + Q&A script.
- New src/metrics/run_phase_a.sh (unattended Phase A: CONDITIONS.md, Pi0.5 bench FP16+INT8, soak, benchmark_app, compile cache, commit/push/message; QUICK=1 smoke run cleans up), collect_run.sh (copy an arm run + telemetry, prints stall_ms, late ticks, J/brick), live_devices.py (judge demo: PatchCore CPU/iGPU/NPU live ms/W/mJ). All tested in the cloud with stand-ins.
- /efficiency policy panel now labels which model and when it was measured.

## 2026-12-06 ~06:15 CET: Pi0.5 results into BEFORE_AFTER + /efficiency
- BEFORE_AFTER.md: Pi0.5 section (Phase A bench/soak/compile, Phase B b1-b3) + 5 slide lines.
- Pi0.5: CPU 10,636 → iGPU 183 ms/chunk (58×, 28× less energy); INT8 iGPU 142 ms, 6.5 → 3.8 GB, accuracy within noise; compile cache 18.1 → 1.5-1.9 s; PatchCore NPU 155 mJ vs CPU 1,409 (9×); soak 19.3 W, max 57 °C, 0 throttles. Arm: async wait 215 → 0 ms/chunk, place 6.0 → 3.5 s; INT8+async 4/4 placed; ~610-660 J/brick.
- /efficiency: new first chain step "compile → OpenVINO cache"; compile rows merged across all bench files (newest per model) so Pi0.5 shows, not SmolVLA. Slide PNGs re-rendered (project files pitch/efficiency/).
- Open: J/brick with full pick runs, Phase D when pick_2cam_v2 lands, INT8/async demo decision (both passed keep rules), 1/3 inspection miss, PatchCore pre-processing (~30 ms/view) optional.

## 2026-12-06 ~12:35 CET: Pre-judging audit; detector v5 device flag
- Audit: default detector is patchcore_v5 and runs on CPU (detector_v5.py device="CPU"), so the pitch/dashboard "PatchCore on NPU" claim does not hold for the demo config. Async chunks + INT8 place passed keep rules but are not defaults; ./sort --async-chunks alone uses lead 5, Pi0.5 needs --async-lead 9.
- Added opt-in sort_cycle --detector-device (default CPU, unchanged) and src/vision/check_v5_device.py (scores saved frames on CPU/NPU/GPU: compiled device, ms p50, max score diff, verdict flips). Smoke-tested in cloud with stand-in model (NPU absent -> CPU fallback reported).
- Open: run check_v5_device on a real run's frames; if 0 flips, demo with `-- --detector-device NPU --async-chunks --async-lead 9`; bench v5 per device for the dashboard.

## 2026-12-06 ~12:30 CET: Pitch pack for Michal
- docs/pitch/PITCH_PACK.md (structure, spine, measured numbers, product numbers, claims rules) + docs/pitch/img/ (real photos, heatmaps, efficiency PNGs). Sent to Michal so his agent can build slides.

## 2026-12-06 ~12:45 CET: /efficiency page simplified (Peter: focus, no duplicates)
- 5 KPIs (policy step FP16 as deployed, inspection ms+mJ, J/brick, thermal headroom, inference share); removed throughput KPI, cost panel, separate PatchCore panel, 8-row VLA table, concurrent stress-test note, voice row, soak latency lines (×5 scaling).
- New "Same model, each engine" bars (policy CPU/iGPU FP16/INT8; PatchCore mJ CPU/iGPU/NPU); sync vs async table shows arm wait + place time; soak chart = package °C vs critical line.
- server.py: J/brick falls back to newest collect_run.sh SUMMARY.json (b3: 660 J, 183 Wh/1,000 bricks).

## 2026-12-06 ~12:40 CET: Dashboard accuracy pass before judging (thread "Plan a rubric-optimized pitch")
- Commit 8938999 (src/dashboard): shows only the current sort run (events + PatchCore decisions since the newest "sort_cycle started"), Isaac Sim view removed, HOMING/ESTOP no longer scramble the control-loop boxes, camera label = overhead + wrist inset (side D415 heat map during INSPECT), classifier/P(defect) fields (not in the loop) replaced by "view n of 4" and score type, "Sort accuracy" (no ground truth logged) replaced by pick success = placed / pick tries.
- Checked with a fake old + current run under Playwright: old run hidden, no JS errors. Needs a dashboard server restart on the laptop.

## 2026-12-06 ~13:05 CET: Dashboard + efficiency page for the 2-min judge walk-through (thread "Plan a rubric-optimized pitch")
- Main page (src/dashboard/index.html): KPI row per run only (bricks sorted, defects caught, time per brick, inspection ms/view CPU→NPU, inspection energy/brick CPU→NPU, run time from run start); pick success removed; per-view ✓/✗ chips with scores; square heat map; device/power panels moved to the efficiency page.
- Efficiency page (efficiency.html, commit d787e99): live strip (W, °C, phase, inference, bricks, 1 s poll of /api/state), live control-loop state diagram (7 states + engine per state), rubric ✓ labels on the 5 KPIs, detail panels folded for Q&A.
- server.py: run scoping by "sort_cycle started", self-restart on file change (os.execv). docs/efficiency_20261205/METHODS.md = how each number was measured; docs/pitch/PITCH_PACK.md slide 5 content.
- Checked on a simulated run under Playwright: 0 JS errors. Screenshots /mnt/project-files/dashboard/sim_*_v4_2026-12-06.png.
- Open: laptop needs one `git pull --rebase --autostash && pkill -f src/dashboard/server.py` (old process showed 76 bricks); sim J/brick 441 is an artifact (real ~610-660 J).

## 2026-12-06 ~13:20 CET: Efficiency page, live + before→after, animated state machine (thread "Plan a rubric-optimized pitch")
- efficiency.html: each live tile (power, temp, policy ms, inspection ms, time per brick) now has a "how we got here" box: before → after, factor, what we changed (CPU→iGPU 10,636→183 ms; 155→5.6 J/chunk; CPU→NPU 1,409→155 mJ/view; soak 57 °C/0 throttles; async place 6.0→3.5 s, cache 18→2 s). Optimisation chain moved into the Q&A details.
- Control-loop diagram rebuilt as animated SVG: pulsing active state with timer, flowing edge into it, moving token, retry loop (no grasp), 4 live view dots in INSPECT, verdict fork to the good/defect plate, next-brick loop, STOP/E-STOP banner. Sim run: 0 JS errors. Screenshot /mnt/project-files/dashboard/sim_efficiency_v6_2026-12-06.png.

## 2026-12-06 ~13:12 CET: Reverted animated state diagram (thread "Plan a rubric-optimized pitch")
- Peter preferred the previous box-row diagram; efficiency.html state diagram restored, before→after boxes under the live tiles kept.

## 2026-12-06 ~13:15 CET: Checked efficiency-page calculations (thread "Plan a rubric-optimized pitch")
- Traced every number to code; Q&A table added to docs/efficiency_20261205/METHODS.md. Fixed label: J/brick is RAPL package (chip), not whole laptop. Live inspection ms includes Python preprocessing (bench 29 ms is pure inference).

## 2026-12-06 ~13:25 CET: Removed 3D twin from main dashboard (thread "Plan a rubric-optimized pitch")
- index.html: twin toggle, twin layer, three.js import and view-mode code removed; camera only. Sim run: 0 JS errors. assets/twin.js left in place, unused.
