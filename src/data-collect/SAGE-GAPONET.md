# Measure the SO-101 actuation gap

Use SAGE after motor calibration and before a large demonstration run. It measures how the real and simulated follower respond to the same physical joint targets. For the hackathon, first collect a small set of matched runs and plot the errors. Use GapONet only if the error is repeatable and basic calibration and simulator adjustments leave a gap that matters for pickup or placement. NVIDIA reports **eight hours of real SO-101 trajectories** for its training study. The short plan below is a proposed pilot. [NVIDIA SO-101 case study](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html)

## Quick start

### Record on the robot station

Use the station's calibrated SO-101 leader and follower with the gripper empty. The adult station operator runs the command in an interactive terminal, controls the leader and motor power, and supports the follower before disconnect. Keep the bench clear of contact and start both arms in the same stationary pose. Connecting can energize the follower. Use the station's power switch for an immediate stop. [Station setup](TELEOP.md#set-up-the-real-station)

From the repository root, use the station's LeRobot environment with NumPy and Feetech support. Close any Studio session holding the arm ports. The station preset finds the leader (`5C93149332`) and follower (`5B8E115559`) by USB serial under `/dev/serial/by-id`. It loads the checked-in files as LeRobot IDs `leader` and `follower` through a temporary calibration directory. [Stable motor calibrations](../../calibrations/stable/README.md)

```bash
python src/data-collect/sage_record.py --stable-station \
  --output src/data-collect/captures/sage --run pilot01-repeat01
```

If the preset reports a missing device, check `ls -l /dev/serial/by-id/` on the station. The `ttyACM` numbers can change after a replug. If you need to select ports explicitly, use `udevadm info --query=property --name=/dev/ttyACM0` to check `ID_SERIAL_SHORT` for each port. Restore the files using the stable calibration README, then pass `--leader-port`, `--leader-id leader`, `--follower-port`, and `--follower-id follower`.

1. Type `CONNECT` when the station is ready, then press `s` to record. Hold the starting pose briefly. Move the leader slowly through a short reach, reverse direction, and hold again.
2. Press `f` to save and disconnect, or `x` to discard and disconnect. The default duration cap is 30 seconds. Run separate captures with new names for the other repeats.
3. Copy the whole `src/data-collect/captures/sage/real/so101/custom/pilot01-repeat01/` directory to the simulation machine. Keep that copy as the fixed reference for all candidates.

The capture contains SAGE's `control.csv`, `state_motor.csv`, `event.csv` and `joint_list.txt`, plus `capture.json`. It logs the target returned by LeRobot after its relative target limit and the measured follower positions. Timestamps are actual host timestamps in microseconds. The requested rate is 50 Hz by default. Check the measured rate and maximum gap in `capture.json`. Velocities come from position differences and torque is an uncalibrated current-based estimate. Only positions are scored by the comparison script.

The default joint conversion uses the nominal Isaac workshop ranges. The LeRobot files calibrate the encoders. For the sim comparison, verify that the directions, zero positions and jaw opening match this follower before interpreting the errors. For a measured Isaac joint map, pass `--joint-map PATH.json` at capture time. It takes the six exact SAGE joint names, each mapped to two measured angles in radians. The angles correspond to normalized −100 and +100 for arm joints and 0 and 100 for `Jaw`. A descending pair represents a reversed joint. The map is saved in the capture. The fitted offsets in [the classic station config](../../calibrations/station/README.md) are defined in its MuJoCo joint coordinates.

### Compare on the simulation machine

Use the project simulation environment with Isaac Lab 2.3.2, Isaac Sim 5.1 and the checked-in SO-101 USD. The command runs headless, with the workshop arm on its fixed base and the gripper unloaded. Follow the [container setup](README.md#simulation-setup) if needed. The copied recording and the results directory must both be visible inside the container. With the README mounts, put the copy under the host's `src/data-collect/captures/sage` and run the following from `/project/src/data-collect` inside the container.

```bash
REAL=/captures/sage/real/so101/custom/pilot01-repeat01
RESULTS=/captures/sage/trials/pilot01-repeat01
/isaac-sim/python.sh sage_compare.py --real "$REAL" --output "$RESULTS/baseline"
```

On a native Isaac Lab installation, use its Python interpreter and the corresponding paths to `sage_compare.py`, the recording and the results. This command reads files locally and needs no LeRobot installation or robot connection.

### Run the actuator tuning loop

Each candidate is a JSON object keyed by SAGE joint name. Fields are `stiffness`, `damping`, `effort_limit_sim` and `velocity_limit_sim`. Omitted values use the workshop configuration. For example, save the following as `/captures/sage/wrist-damping-01.json`.

```json
{
  "Wrist_Pitch": {"damping": 0.65}
}
```

```bash
/isaac-sim/python.sh sage_compare.py --real "$REAL" \
  --actuators /captures/sage/wrist-damping-01.json \
  --output "$RESULTS/wrist-damping-01"
```

Give the agent the recording path and a writable results directory. Have it run the baseline, write one candidate JSON per trial, and invoke the same comparison command with a new output directory each time. Rank successful trials by the lowest `score_rmse_rad` in `metrics.json`. This is the mean of per-joint position RMSEs. Use `--score-joint Wrist_Pitch` on every trial, including the baseline, if the goal is specifically wrist pitch. The flag can be repeated for several joints. Keep the recording, physics rate, device and score joints fixed while comparing candidates. Use the per-joint peak errors and `traces.csv` to check what changed. Test the best candidate and baseline on a separate capture before adopting the change.

The comparison initializes the simulation from the first measured pose at rest. It holds each target from its recorded timestamp to the next target, quantizes command application to the workshop's 120 Hz physics step by default, and scores simulated positions at the actual measurement times without shifting the traces to improve the score. `metrics.json` includes the effective actuator settings and hashes of the input files. It appears with `traces.csv` after the trial completes. Treat a nonzero exit or missing `metrics.json` as a failed trial. Use free-motion recordings for this comparison. Pickup, release and payload effects need a separate matched scene.

## How much to collect

| When | Proposed collection | Decision |
| --- | --- | --- |
| First setup | 1 unloaded motion of 10–20 s, repeated 3 times on the follower. Match each run to the same simulated motion. | Continue when command units and timing agree and repeated real traces are consistent. |
| Before a full session | 10 distinct, reviewed 20–30 s motions, 3 real repetitions each. Include reaches, reversals, inspection holds and releases. Include the empty gripper and the measured brick payload where appropriate. | This gives 10–15 minutes of active motion. Reserve 6 motions for training, 2 for validation and 2 for the final test. Keep related versions of a motion in one split. Keep repeats together. |
| After a change | Repeat the 3 baseline runs after a motor, calibration, servo setting, gripper, wrist mount or payload change. Repeat the simulation when the USD, actuator model or time step changes. | Compare with the last baseline before combining sessions. Add examples where the held-out errors affect the task. |

Log the motion ID and revision, repetition, calibration ID, payload mass, grasp state, servo settings, actual rate and any stops. Mark contact failure separately from free-motion tracking error. For matched contact trials, reproduce the brick geometry, mass, grip and initial pose in the simulation. Keep unreliable runs for diagnosis and exclude them from model fitting.

## Set up upstream SAGE scripts for prerecorded motion replay

Run these commands once on the simulation machine. Record the revision with the session. Use the same SAGE revision on the station computer. Follow the [SAGE installation instructions](https://github.com/isaac-sim2real/sage/blob/5b31cfa/README.md#installation) for the simulator and the [SO-101 setup instructions](https://github.com/isaac-sim2real/sage/blob/5b31cfa/docs/LEROBOT_REAL.md) for the real driver.

```bash
git clone https://github.com/isaac-sim2real/sage.git
cd sage
git checkout 5b31cfa
git rev-parse HEAD
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Prepare a matched pair

Use the SAGE checkout on the simulation machine and the station computer. Record the Git revision on both. Use separate copies of the motion file because the two drivers use different jaw units. The example below calls the motion `pilot01`. Use a short motion from the normal pick and place workspace. Begin with a hold, a slow movement, a reversal and a final hold. For a first check of an arm joint, keep the jaw fixed and empty.

1. Use a separate SAGE environment. The upstream simulation setup lists Isaac Sim 5.0.0, Isaac Lab 2.2.0 and an NVIDIA GPU. Install the SAGE requirements and put its repository root on `PYTHONPATH`. The real collector needs LeRobot with Feetech support, the correct follower serial port and its calibration JSON. It looks under `~/.cache/huggingface/lerobot/calibration/robots/<robot-type>/<robot-id>.json`. Verify that the file belongs to this follower. [SAGE setup](https://github.com/isaac-sim2real/sage/blob/5b31cfa/README.md#installation) · [Real collector setup](https://github.com/isaac-sim2real/sage/blob/5b31cfa/docs/LEROBOT_REAL.md)
2. Prepare a CSV `.txt` with exactly six columns. Use the header `Rotation,Pitch,Elbow,Wrist_Pitch,Wrist_Roll,Jaw`. The real driver takes values in column order. The first five are radians about calibrated encoder midpoints. The real jaw is a fraction of its calibrated travel from 0 to 1. The simulator sends joint targets in radians, including the jaw. For a verified closed-to-open linear mapping, a project jaw command of 50 becomes `u = 50/100 = 0.5` on the real side and `q_closed + 0.5 × (q_open − q_closed)` radians on the simulator side. Measure the endpoints and check the middle opening. Use a measured curve if the linear map misses it. Convert recorded jaw states and velocities to common units before scoring. Keep the two input versions under the same motion name. [Real conversion](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/real_so101/so101_lerobot_collector.py) · [Simulation input](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/simulation.py)
3. Check neutral pose, positive direction and usable range for every joint against the station calibration. SAGE's `JOINT_OFFSETS_RAD` table is unused in the checked driver. Its inversion table affects arm position conversion. Raw velocities and the jaw follow separate conversions. Have the station maintainer verify offsets, signs and velocity units in both directions. Keep a copy of the mapping. Our visual demonstration files use −100 to 100 for arm joints and 0 to 100 for the jaw. Use their actual timestamps if you derive a reference from them. Prepare a 50 Hz reference offline. Resampling a 15 Hz camera recording adds no actuator measurements. [SAGE collector](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/real_so101/so101_lerobot_collector.py) · [Project recording format](RECORDING.md)

## Run and inspect one pair

From the SAGE repository root, put the simulator version of your reviewed motion at `motion_files/so101/custom/pilot01.txt`. Pick a new output directory for each session or repetition. This command runs **simulation only**. The SO-101 simulator defaults to 20 Hz control. The real entry point uses 50 Hz. Set the simulator rate explicitly. The example uses the SAGE lesson's gains. To measure the gap for this collector, repeat the comparison with the per-joint stiffness, damping and actuator limits from the [workshop arm configuration](so101.py). Two global gain values cannot reproduce those per-joint settings. Record the settings and USD revision with each result. [Simulation CLI](https://github.com/isaac-sim2real/sage/blob/5b31cfa/scripts/run_simulation.py) · [Robot defaults](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/assets.py) · [Workshop example](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html)

```bash
RUN=output/pilot01-repeat01
"$ISAACSIM_PATH/python.sh" scripts/run_simulation.py \
  --robot-name so101 --motion-source custom \
  --motion-files motion_files/so101/custom/pilot01.txt \
  --valid-joints-file configs/so101_valid_joints.txt --output-folder "$RUN" \
  --fix-root --physics-freq 200 --render-freq 200 --control-freq 50 --kp 100 --kd 2
```

**A trained adult station operator controls the powered follower, motor power and stop.** The student can prepare the motion, check the simulation and inspect the logs. The adult first reviews the complete path on the actual bench, including approach and return. The stock collector writes servo settings, enables torque and moves to frame one **before** its Start prompt. Its initial pose check is commented out. After the trajectory, it moves to a fixed packed pose. Preview both transitions separately and resolve any clearance or calibration issue before connecting the driver. Use a short, slow, reviewed trajectory for the first run. [Physical collector sequence](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/real_so101/so101_lerobot_collector.py)

For the adult's approved replay, the real checkout must contain the hardware version at `motion_files/so101/custom/pilot01.txt`. The `scripts/run_real.py` entry point takes `--robot-name so101`, `--motion-files custom/pilot01.txt`, `--output-folder` with the same run path, and the station's `--robot-port`, `--robot-type` and `--robot-id`. Keep manual confirmation enabled. Bring both output directories onto the analysis computer. Each must end in `so101/custom/pilot01`, under `real/` and `sim/` respectively. Reusing the same path can overwrite the earlier run. [Real CLI and path rules](https://github.com/isaac-sim2real/sage/blob/5b31cfa/scripts/run_real.py)

Keep the original files. `control.csv` contains the requested targets before encoder clipping. `state_motor.csv` contains position, velocity and a current-based estimate of torque. Save `joint_list.txt` and the real `event.csv`. Time is in microseconds on the real side and seconds on the simulation side. The real collector assigns the same loop timestamp to the command and its subsequent serial reads. Check actual sample intervals against 20 ms, gaps and clipping. A delayed or clipped command can look like actuator error. Run the analysis on copies with consistent joint units. [Data writer](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/real_so101/so101_lerobot_collector.py) · [Analysis code](https://github.com/isaac-sim2real/sage/blob/5b31cfa/sage/analysis.py)

```bash
python scripts/run_analysis.py --robot-name so101 --motion-source custom \
  --motion-names pilot01 --sample-freq 50 --output-folder "$RUN" \
  --valid-joints-file configs/so101_valid_joints.txt
```

Check that the two command traces overlap. Inspect position error at direction changes, steady holds and jaw closure. Use per-joint RMSE and the peak error near the grasp. Inspect lag relative to the measured sample interval. The summary is in `$RUN/metrics/so101/custom/metrics_summary.xlsx`. [Analysis CLI](https://github.com/isaac-sim2real/sage/blob/5b31cfa/scripts/run_analysis.py)

## Fit and test an SO-101 GapONet model

The published GapONet example uses a humanoid Isaac Lab task, 27-joint sample data and a humanoid checkpoint. An SO-101 run needs a six-joint task, its asset and actuator model, a joint map and a loader for the paired data. The upstream NPZ format includes `real_dof_positions`, `real_dof_velocities`, `real_dof_positions_cmd`, `real_dof_torques`, `joint_sequence` and optional `payloads`. Validate the current-to-torque estimate before using it as a training signal. Document any change to the input features. [GapONet release and new-robot instructions](https://github.com/jiemingcui/gaponet/blob/dcb32c0/README.md) · [NVIDIA integration status](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html)

For the adaptation, use one sequence per motion and repetition. Keep measured joint positions, measured velocities, commands and timestamps in the same joint order. Record the payload for the run. Make each training window from one continuous run. Reset the model history at the start of the next run. Use the six-joint simulator to apply the model output and compare the resulting motion with the measured real trajectory. Keep the saved map of units and joint directions with the checkpoint.

First compare the original simulator, a simulator with calibrated gains and delay, and the learned correction in simulation. Tune on validation motions. Score the untouched test motions with the same commands and payloads. Compare joint RMSE, jaw opening error and peak error at grasp or release. Check whether the change also improves pickup and placement. If repeated runs vary more than the improvement, collect more independent motions before drawing a conclusion. A learned model that improves simulated tracking still needs a separate adult-led hardware review and test before use on a powered arm.

Start any integration in the simulator. The planner and simulated leader send joint targets through `Station.step()` in the [collector](station.py). A six-joint simulator adapter can apply the learned actuator response there. Record the original command and the resulting measured state. Generate new demonstrations only after a held-out comparison shows an improvement. The current project does not include this adapter or a trained SO-101 checkpoint.
