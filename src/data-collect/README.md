# Collect SO-101 brick demonstrations

Simulation runs collect the pick by default. Each episode ends with the selected brick at the inspection point in the closed gripper. Use `--task pick-place` to collect a full transfer.

Each simulation frame contains RGB images, six measured joint positions, and six joint targets. The physical recorder also saves depth from the two D415 cameras. The pick instruction uses the brick color. The place instruction uses both colors. [Collector diagram](ARCHITECTURE.md) · [Data format and export](RECORDING.md)

For paired real and simulated actuator measurements, use the camera-free recorder and headless comparison command in the [SAGE and GapONet station guide](SAGE-GAPONET.md#quick-start).

## Choose a collection mode

| Mode | Who controls the arm | How the stages change |
| --- | --- | --- |
| Real teleop | The SO-101 leader controls the physical follower. | Press a key at inspection. Resume after inspection. Confirm a successful placement. |
| Sim teleop | The same leader controls the workshop arm in Isaac Sim 6.2. | Press `s` to start. Press `i` to confirm presentation and save. Use `--task pick-place` for the full cycle. |
| Planner | An inverse kinematics solver sends joint targets to the simulated arm. | The recorder checks the brick at inspection. A full transfer also checks placement. |

### Simulation setup

Local and Modal runs use the same Isaac Sim 6.2 entry point and arguments. Run these commands from the repository root. Set `ISAAC_PYTHON` to the Python launcher for your Isaac Sim 6.2 installation. The interpreter needs h5py, NumPy, SciPy, and OpenCV.

Use `--domain-randomization` for sim-to-real collection. This mode records the overhead and wrist cameras at 640 × 360 and mixes brick shapes in each scene. It keeps the inspection waypoint from the station calibration. The seed controls the camera, surface, actuator, and motion changes. Randomized planner runs also apply a force and torque to the gripper. Use `--no-gripper-wrench` to disable these loads. Policy evaluation disables them. Each episode has a matte table finish. The collector saves the roughness and refractive index in `station.domain_randomization.table_finish`. Use separate output directories and seed ranges for parallel jobs.

For a small local check, run one environment at 80 × 60 pixels.

```bash
"$ISAAC_PYTHON" src/data-collect/collect.py planner --output captures/smoke \
  --envs 1 --episodes 1 --width 80 --height 60 --seed 1
```

For Modal, sign in with the Modal CLI. The wrapper installs the simulator on an RTX PRO 6000 worker and passes the arguments to the same script. Use a new relative output directory to save the recordings on the capture volume. Modal retains the worker log.

```bash
modal run --detach src/data-collect/modal_collect.py::collect planner \
  --output station-120 --episodes 120 --envs 3 --seed 0
modal volume get so101-station-test station-120 ./station-120
```

Both simulation modes load the two-parameter SAGE fit from [actuators.toml](actuators.toml). The shared damping-to-stiffness ratio is 0.147 s. The jaw speed limit is 1.23666667 rad/s. The collector checks the settings in PhysX and saves the applied overrides in each episode's `actuator_profile` metadata. Use `--actuators PATH` for a different compact TOML file or a SAGE per-joint JSON file. The JSON accepts `stiffness`, `damping`, `effort_limit_sim`, and `velocity_limit_sim`. Omitted JSON fields use workshop values.

Use `--physics-hz 200 --fps 50` to match the fit's physics and command rates. For a 30 Hz policy, use `--physics-hz 210 --fps 30` for seven physics steps per frame. Each command produces one recorded frame. The timestamp gives the actual physics tick. The defaults are 210 Hz physics and 30 frames per second.

For sim teleop, give Isaac Sim access to the display and the calibrated leader. Install LeRobot with Feetech support in the simulation environment.

```bash
"$ISAAC_PYTHON" src/data-collect/collect.py sim-teleop --output captures/sim-teleop \
  --leader-port "$LEADER_PORT" --leader-id "$LEADER_ID"
```

For real teleop, use the hardware command, camera settings, and operator controls in the [teleop guide](TELEOP.md).

### Use a `classic` camera calibration

Both modes load the checked-in [station calibration](../../calibrations/station/local-cameras.json). Use `--calibration PATH` to load a different camera JSON file. Use `--no-calibration` for the nominal poses and fields of view.

The recorder maps `inspection` to `side`, `overview` to `overhead`, and `wrist` to `wrist`. It records all three views at 1280 × 720 by default. The two fixed views use the simulation corrections in the station calibration. The calibrated wrist mount is fixed relative to the gripper. `--width` and `--height` override the saved dimensions for all cameras. `--wrist-width` and `--wrist-height` take precedence for the wrist. The collector scales the intrinsics to match and uses the saved optics in place of the FOV settings.

The planner can tilt the brick toward the inspection camera to reach the sampled point. If you use a camera pose that puts this point outside the arm's reach, set `--inspection X Y Z` to a reachable point.

Each view uses one tiled RGB render product across the parallel environments. The collector applies each camera's calibration to its tile.

### Episode resets

Use `--envs` to set the maximum number of parallel environments. Use `--episodes` to set the number of successful episodes. Between groups, the planner assigns new seeds and resets the existing bodies. It keeps the cameras, render products, and physics scene. It retries rejected demonstrations with fresh layouts. Omit `--episodes` to make one attempt per environment.

Omit color arguments to sample the target colors. A rejected attempt leaves the successful files from other environments available. Keep the small local tests in their own directory. Each LeRobot export needs consistent dimensions per stream and a common frame rate. [Export command](RECORDING.md)

## Station settings

| Setting | Default |
| --- | --- |
| Inspection position | The brick center is 115–135 mm in front of the selected lens, within 1 mm per axis of the ray through the image center. Use `--inspection X Y Z` to set the position in metres in the table frame. |
| Inspection view | `--inspection-camera side`. Both D415 cameras record in either role. |
| Side D415 | The default pose approximates the calibrated inspection camera. Use the station calibration for its measured pose. |
| Overhead D415 | Optical center 0.30 m above the table, looking down at an angle. |
| Camera optics | Ideal pinhole cameras. Initial vertical fields of view are 43° for the D415 views and 60° for the wrist. Set `--d415-vfov` and `--wrist-vfov` from measurements for cloud runs. |
| Brick shape | All arena and plate bricks use 2-2-2. Use `--shape 4-2-1` or `--shape 2-2-4` to change every brick. |
| Colors | Random brick colors are red, orange, yellow, green, lime, blue, purple, and pink. An explicit target color can use any asset variant. Plate colors are green and blue. The old `--plate-color light_blue` option selects the blue plate. |
| Contact | PhysX uses a convex hull for each loose brick and a static triangle mesh for each plate. The assumed brick mass is 18 g. |

Each scene starts with 1–6 bricks inside the tape. Each plate starts with 0–5 bricks. The planner reserves a clear drop site on both plates. Only the target brick has the requested pick color. The green plate stays nearer the robot than the blue plate. Each plate moves by up to 4 mm and rotates by up to 2° between scenes. The tape dimensions and nominal plate poses are estimates from the station photo. The seed also varies the white ambient light, parallel ceiling strips, and soft window light. Set the lighting ranges in `lighting.toml`, or supply a second file with `--lighting PATH`. [Lighting settings](LIGHTING.md) Without a calibration file, the wrist mount varies by ±2 mm and ±2° per axis. The side and overhead cameras stay fixed. The raw file contains the sampled settings and simulator poses. The planner reads the poses directly from PhysX.

Each arena and plate brick starts with a uniform random 3D rotation. The arm holds its home pose for two simulated seconds while the bricks settle. Recording starts at simulation time zero relative to the end of settling. The metadata stores the spawn orientation and settled pose. The planner uses the settled face for a vertical grasp and rejects moving bricks and targets tilted more than 15° from a face-down pose. It lifts the brick and holds it at inspection. In pick-place mode, it then moves to the plate, opens the jaw, and withdraws. It uses the near side of the blue plate. Inspection decisions are external to this project. The scripts collect demonstrations. Policy training is a later step.

## Evaluate a pick checkpoint in simulation

Run the simulator with Isaac Sim 6.2. Set `POLICY_PYTHON` to the Python executable from the checkpoint's LeRobot environment. Set `MODEL` to its pretrained model directory. The runner loads the checkpoint, processors, and camera metadata once. Each episode supplies new overhead and wrist images and measured joints after each simulated action.

```bash
"$ISAAC_PYTHON" src/data-collect/evaluate_pick.py --model "$MODEL" \
  --policy-python "$POLICY_PYTHON" --episodes 10 --seed 900000 \
  --max-steps 300 --output results/pick-eval.jsonl
```

Use the same seeds when comparing checkpoints. The runner uses the checkpoint's first training instruction by default. For a color-conditioned policy, supply its training text with `--task 'Bring the {brick_color} brick to the inspection point.'`. Camera names and image sizes come from `vla_meta.json`. This station supplies overhead and wrist RGB. Set `--policy-device cpu` to reserve GPU memory for the simulator.

The report has one JSON line per settled scene. The evaluator skips unsettled seeds, logs them to the console, and tries the next seed until it has evaluated `--episodes` settled scenes. Use `--max-scenes` to set the maximum number of seeds to try. A successful policy must hold the selected brick within 16 mm of the inspection point for 0.3 seconds. Moving another brick more than 12 mm ends the attempt. A timeout counts as a failure. The report includes the final brick position, the requested inspection point, their distance in metres, the success flag, and the video path. Each video shows overhead on the left and wrist on the right, from the first observation through the last action. Use `--video-dir` to select the output directory. Each control step represents 1/30 second in the simulation. The step limit defaults to 300.

## Local checks

Previous Isaac Sim 5.1 checks and camera previews are available for reference. [Recorded camera views](camera-views.jpg) · [RGB and mask preview from an older recording](mask-preview.png)

The historical local recordings are in `src/data-collect/captures/local-check/`. The exported datasets are in `src/data-collect/datasets/local-check/pick/` and `src/data-collect/datasets/local-check/place/`. Git ignores these outputs.
