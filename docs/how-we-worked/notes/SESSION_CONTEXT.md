# Session context (Peter's laptop)

> **5 Dec 18:15:** for running models on the arm (place SmolVLA, wrong-arm guard) and the pick → inspect → place control-loop plan, read `docs/PLACE_RUN_HANDOFF.md` first.

Last updated: Sat 5 Dec 2026, 01:25 Zurich. Detailed history: `PETER_INTEL_CLAUDE_RECORD_OF_WORK.md` at the repo root.

## Laptop

HP OmniBook Ultra 14, Intel Core Ultra X9 388H (Panther Lake), Arc B390 iGPU, NPU, Ubuntu 26.04, kernel 7.0, user `intel`.

| What | Where / how |
|---|---|
| Claude Code | `~/.local/bin/claude`. Run `claude remote-control` after every reboot so project threads can reach the laptop. |
| git / gh | Only inside the conda env `lerobot312` (`source ~/miniforge3/bin/activate lerobot312`). gh is logged in as peterk05. |
| LeRobot | 0.7.1 at `~/lerobot`, conda env `lerobot312` (Python 3.12). |
| Physical AI Studio | Organizers' `erh2026` branch at `~/physical-ai-studio`. Start with `~/start_studio.sh`, then open http://localhost:3000 (backend :7860, logs `~/studio-backend.log`, `~/studio-ui.log`). |
| Studio calibration DB | `~/.local/share/physicalai/data/physicalai.db` |
| Anomalib + OpenVINO env | `~/anomalib-env` (Python 3.12): anomalib 2.8.0 [openvino,xpu], torch 2.15.0+xpu, openvino 2026.5.0, nncf 3.5.0. Separate from Studio's env on purpose. |
| OpenVINO team scripts | `~/openvino-tools`: device_check, bench, bench_policy, export_patchcore, async_policy, telemetry. |
| Scratch | `~/ov-env` and the failed py3.10 conda env `lerobot` can be deleted. |

### Driver and permission scripts (all already run)

- `~/intel_setup_sudo.sh`: adds the user to the dialout/render/video groups and adds the Intel Edge Pack APT source. Its `apt install` step failed on 26.04.
- Kobuk fix (the script was deleted after it ran): added the Kobuk snapshot source `20260830T100000Z`, as Intel's Edge Pack APT page lists for Resolute. Edge Pack pins Kobuk builds of libigdgmm12, libze1 and intel-gsc.
- `~/intel_edgepack_install_sudo.sh`: `apt install -y --allow-downgrades intel-edge-base-standard`. Edge Pack downgrades 6 Mesa packages, and plain `-y` refuses to. It also adds a tmpfiles rule so the RAPL energy counters are readable on every boot (needed for power numbers).
- `~/fix_arm_ports.sh`: udev rule (1a86:55d3, MODE 0666) so the arm serial ports stay usable after every replug.

### OpenVINO status: CPU, GPU and NPU all working

`ov.Core().available_devices` = `['CPU', 'GPU', 'NPU']` (Arc B390 iGPU, NPU "Intel AI Boost", arch 5010). `torch.xpu.is_available()` = True, so Anomalib can train on the iGPU.

Test model: ResNet-50, FP16 IR, 1x3x224x224, LATENCY hint. Command: `~/anomalib-env/bin/python ~/openvino-tools/bench.py ~/ov-models/resnet50.xml --n 200 --idle-s 15`. Package power at idle was 3.3 W.

| Device | p50 ms | p99 ms | Package W | Net mJ per inference | Cached compile s |
|---|---|---|---|---|---|
| CPU | 11.31 | 13.40 | 39.9 | 418.5 | 0.028 |
| GPU | 0.97 | 1.05 | 32.6 | 28.8 | 0.023 |
| NPU | 1.29 | 2.45 | 15.2 | 16.5 | 0.013 |

The GPU is fastest. The NPU uses the least energy per inference, about 25 times less than the CPU and 1.7 times less than the GPU. Always set `CACHE_DIR`: a cached compile takes about 0.02 s.

## Arms (SO-101)

| Arm | USB serial | Port now | Power |
|---|---|---|---|
| Leader | 5C93149332 | /dev/ttyACM0 | 5 V |
| Follower | 5B8E115559 (new board after a swap) | /dev/ttyACM1 | **12 V brick** |

- Port names change with plug order. Studio matches arms by serial number, so the port names don't matter.
- Both arms are calibrated in Studio, with calibration ids `leader` and `follower`. **Do not recalibrate after recording demos.**
- Health check: all 12 motors respond, and the EEPROM offsets match the calibration saved in Studio.
- **Open issue:** the follower supply read 5.4 V, but it needs about 12 V (Studio expects at least 7 V). Move the follower to the 12 V brick and check the two bricks aren't swapped.

### Lessons from calibrating wrist_flex

- The leader's wrist_flex servo had a stale multi-turn count (it read -3639 with offset 0). Power-cycling the arm cleared it.
- When you click homing, hold wrist_flex halfway between its two stops, or tilted 10 to 15 degrees. If the raw reading sits at 0 or 4095 in the middle pose, the homing offset overflows (-2047) and calibration fails with "... does not fit min_position_limit".
- Studio's UI freezes on "Writing Calibration" instead of showing that error. If it hangs, check the backend log.
- Last resort: remount the wrist_flex horn rotated 180 degrees.
- The leader's final wrist_flex range is 902 to 3226.

## Cameras

| Camera | Notes |
|---|---|
| RealSense D415 #1 | USB 3 (5 Gb/s) via the hub. OK. |
| RealSense D415 #2 | **On a USB 2 (480 Mb/s) port. Move it to a USB 3 port**, or depth and frame rate will be limited. |
| USB2.0_CAM1 (05a3:9230) | Wrist camera, USB 2 via the hub. |
| HP 5MP built-in | Not used for the task. |

Decide which camera does what. Suggestion: one D415 overhead to find bricks, one D415 as the inspection view, and USB2.0_CAM1 on the wrist for grasping.

## Plan and gates

Judging is 25% each for task success, Intel integration, efficiency, and creativity and presentation.

- **Fri night:** follower on the 12 V brick, teleop test, add the 3 cameras in Studio, record 5 practice demos.
- **Sat 12:00 gate:** a working **scripted sort** as the safety net (pick, inspect, put in the good or bad bin), plus 50 or more clean demos.
- **Sat afternoon:** train **ACT** in Studio on the demos (on Modal), export it, run it on the **iGPU** through OpenVINO. **PatchCore** defect detection on the **NPU** (FP16, static 1x3x256x256, small coreset), trained on about 200 real crops of good bricks. Isaac Sim synthetic data is a bonus, best used for a YOLO11n brick locator, not for PatchCore. If a pick looks wrong, inspect again and re-grasp.
- **Sat 20:00 gate:** everything running in OpenVINO, with latency, power and temperature logged (`telemetry.py` plus `bench.py`).
- **Sat 23:59:** feature freeze and a recorded backup run.
- **Sun:** demo showing before and after latency and energy per device, plus the pitch.
- **Plan B:** if the learned policy isn't reliable, demo the scripted sort with NPU inspection. That still scores on integration and efficiency.

## Next steps

1. Move the follower to the 12 V brick, and move D415 #2 to a USB 3 port.
2. In Studio, add the 3 cameras to the environment, test teleop, and record 5 practice demos.
3. Build the scripted sort for the Sat 12:00 gate.
4. Collect about 200 good brick crops, run `~/openvino-tools/export_patchcore.py`, then `bench.py` on CPU, GPU and NPU. If the NPU p50 is above 50 ms, shrink the coreset or move to the GPU.
5. Train ACT, export it to OpenVINO, and run `~/openvino-tools/bench_policy.py <export_dir>` with Studio's Python.
6. Leave `telemetry.py` running during benchmarks and demo runs, to collect the power and temperature evidence.
