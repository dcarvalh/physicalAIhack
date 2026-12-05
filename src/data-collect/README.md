# Collect SO-101 brick demonstrations

Record the task once to get training data for two policies. The first policy takes the selected brick to the inspection point. The second policy starts with the same brick in the closed gripper and puts it on the selected plate.

**You can choose the policy cameras after collection.** Every frame contains wrist RGB, side RGB and depth, overhead RGB and depth, six measured joint positions, and six joint targets. In simulation, each RGB view also has a mask that identifies the robot, table, individual bricks, and individual plates. Both depth maps use metres and align with the color image from the same camera. The two datasets use the brick color for the pick instruction and both colors for the place instruction. [Collector diagram](ARCHITECTURE.md) · [Data format and export](RECORDING.md)

For paired real and simulated actuator measurements, use the camera-free recorder and headless comparison command in the [SAGE and GapONet station guide](SAGE-GAPONET.md#quick-start).

## Choose a collection mode

| Mode | Who controls the arm | How the stages change |
| --- | --- | --- |
| Real teleop | The SO-101 leader controls the physical follower. | Press a key at inspection. Resume after inspection. Confirm a successful placement. |
| Sim teleop | The same leader controls the workshop arm in Isaac Lab. | Use the same keys. |
| Planner | An inverse kinematics solver sends joint targets to the simulated arm. | The recorder checks the brick at inspection and after release. |

### Simulation setup

#### Run Isaac Sim 6.2 on Modal

Install the Modal CLI and sign in. From the repository root, run the commands below. Modal installs Isaac Sim 6.2 with pip on an RTX PRO 6000 worker. The worker reads the station camera calibration and the tuned actuator profile. It uses the local planner profile, runs physics at 210 Hz, and records at 30 frames per second.

```bash
modal run --detach src/data-collect/modal_collect.py::collect --episodes 120 --envs 3 --seed 0 --run station-120
modal volume get so101-station-test station-120/seed-0-count-120 ./station-120
```

One worker starts Isaac Sim once. For this command, it runs up to three environments at a time. Between groups, the shared planner resets the arms, moves the existing bricks and plates, and reuses the cameras. It advances the seed until it saves 120 successful episodes. Rejected attempts do not count. The worker has a 24-hour time limit. Run the download command after collection finishes.

The volume contains one HDF5 file per accepted episode and a collector log. Choose a new run name for a new collection. The `batch` entry point also supports continuous collection. Both entry points accept `--count` as an alias for `--episodes`. For individual seed replay, `batch --seeds 2,19,36` still starts a separate collector for each specified seed.

#### Run Isaac Sim 5.1 locally

Use a Docker image with Isaac Lab 2.3.2, Isaac Sim 5.1, NumPy, SciPy, and h5py. Sim teleop also needs LeRobot with Feetech support and access to the calibrated leader. The container uses its own Python interpreter. The mounts below provide the collector and the scene assets from this repository. [Arm and lighting asset sources](assets/README.md)

From the repository root, start a planner shell. Set `SIM_IMAGE` to an installed image. On this machine the tested image is `robotic-grounding:latest`. The workshop build names its image `teleop-docker:latest`.

```bash
mkdir -p src/data-collect/captures
SIM_IMAGE=robotic-grounding:latest
docker run --rm -it --gpus all --shm-size=1g \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES \
  -v "$PWD/src/data-collect:/project/src/data-collect:ro" \
  -v "$PWD/assets:/project/assets:ro" \
  -v "$PWD/src/data-collect/captures:/captures" \
  -w /project/src/data-collect --entrypoint bash "$SIM_IMAGE"
```

Inside the container, run one small test. The default local profile uses one environment, 160 × 120 pixels, and 15 frames per simulated second.

```bash
/isaac-sim/python.sh collect.py planner --output /captures/local \
  --brick-color yellow --plate-color green --seed 0
```

Both simulation modes load the two-parameter SAGE fit from [actuators.toml](actuators.toml). The shared damping-to-stiffness ratio is 0.147 s. The jaw speed limit is 1.23666667 rad/s. The collector checks the settings in PhysX and saves the applied overrides in each episode's `actuator_profile` metadata. Use `--actuators PATH` for a different compact TOML file or a SAGE per-joint JSON file. The JSON accepts `stiffness`, `damping`, `effort_limit_sim`, and `velocity_limit_sim`. Omitted JSON fields use workshop values.

Use `--physics-hz 200 --fps 50` to match the fit's physics and command rates. For a 30 Hz policy, use `--physics-hz 210 --fps 30` for seven physics steps per frame. Each command produces one recorded frame. The timestamp gives the actual physics tick. The existing collection defaults are 120 Hz physics and 15 frames per second.

For sim teleop, start the workshop's interactive container with its display, USB, and calibration mounts. Add the three mounts shown above. Use a terminal in the container. Set the leader port and calibration ID for your station. [Workshop container setup](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/docker/README.md)

```bash
cd /project/src/data-collect
/isaac-sim/python.sh collect.py sim-teleop --output /captures/sim-teleop \
  --leader-port "$LEADER_PORT" --leader-id "$LEADER_ID" \
  --brick-color yellow --plate-color green
```

For real teleop, use the hardware command, camera settings, and operator controls in the [teleop guide](TELEOP.md).

### Use a `classic` camera calibration

Both `planner` and `sim-teleop` accept the JSON written by `python -m classic.calibrate --output PATH`. To use the [station calibration](../../calibrations/station/local-cameras.json), add `-v "$PWD/calibrations/station/local-cameras.json:/calibration.json:ro"` to the Docker command above. The container's Python needs OpenCV for calibrated views.

```bash
/isaac-sim/python.sh collect.py planner --output /captures/calibrated \
  --calibration /calibration.json --brick-color yellow --plate-color green
```

The recorder maps `inspection` to `side`, `overview` to `overhead`, and `wrist` to `wrist`. It uses the calibrated poses, lens parameters, and per-camera image sizes. The calibrated wrist mount is fixed relative to the gripper. `--width` and `--height` override the saved dimensions for all cameras. `--wrist-width` and `--wrist-height` take precedence for the wrist. The collector scales the intrinsics to match and uses the saved optics in place of the FOV settings.

The planner can tilt the brick toward the inspection camera to reach the sampled point. If you use a camera pose that puts this point outside the arm's reach, set `--inspection X Y Z` to a reachable point.

Depth is rendered in the calibrated, aligned color view of each D415. The raw recording's camera metadata gives the output dimensions, optical calibration, and pose for each stream.

### Cloud collection

The cloud profile starts eight parallel environments at 640 × 480. Set the dimensions to the camera profiles used on the physical station. Use separate wrist dimensions when needed. Set `--envs` to fit the GPU memory. Set `--episodes` to the number of successful episodes to save. For example, `--envs 3 --episodes 100` keeps one Isaac Sim process open. After each group, the planner assigns new seeds, moves the arm home, and resets the bricks and plates in place. It keeps the same cameras, render products, and physics scene. It retries rejected demonstrations with fresh layouts. The last group uses only the environments still needed. Omit `--episodes` to make one attempt per environment.

```bash
/isaac-sim/python.sh collect.py planner --profile cloud --envs 8 \
  --width 640 --height 480 --wrist-width 640 --wrist-height 480 \
  --shape 2-2-2 --seed 100 --output /captures/cloud
```

Omit color arguments to sample the target colors. A rejected attempt leaves the successful files from other environments available. Keep the small local tests in their own directory. Each LeRobot export needs consistent dimensions per stream and a common frame rate. [Export command](RECORDING.md)

## Station settings

| Setting | Default |
| --- | --- |
| Inspection position | The brick center is 115–135 mm in front of the selected lens, within 1 mm per axis of the ray through the image center. Use `--inspection X Y Z` to set the position in metres in the table frame. |
| Inspection view | `--inspection-camera side`. Both D415 cameras record in either role. |
| Side D415 | The default pose approximates the calibrated inspection camera. Use the station calibration for its measured pose. |
| Overhead D415 | Optical center 0.30 m above the table, looking down at an angle. |
| Camera optics | Ideal pinhole cameras. Initial vertical fields of view are 43° for the D415 views and 60° for the wrist. Set `--d415-vfov` and `--wrist-vfov` from measurements for cloud runs. |
| Brick shape | Each brick can be 2-2-2, 4-2-1, or 2-2-4. Use `--shape` to fix the target shape. |
| Colors | Random brick colors are red, orange, yellow, green, lime, blue, purple, and pink. An explicit target color can use any asset variant. Plate colors are green and blue. The old `--plate-color light_blue` option selects the blue plate. |
| Contact | PhysX uses a convex hull for each loose brick and a static triangle mesh for each plate. The assumed brick mass is 18 g. |

Each scene starts with 1–6 bricks inside the tape. Each plate starts with 0–5 bricks. The planner reserves a clear drop site on both plates. Only the target brick has the requested pick color. The green plate stays nearer the robot than the blue plate. Each plate moves by up to 4 mm and rotates by up to 2° between scenes. The tape dimensions and nominal plate poses are estimates from the station photo. The seed also varies the white ambient light, parallel ceiling strips, and soft window light. Set the lighting ranges in `lighting.toml`, or supply a second file with `--lighting PATH`. [Lighting settings](LIGHTING.md) Without a calibration file, the wrist mount varies by ±2 mm and ±2° per axis. The side and overhead cameras stay fixed. The raw file contains the sampled settings and simulator poses. The planner reads the poses directly from PhysX. The D415 depth images are ideal optical-axis distances. For real data the D415 supplies the measured depth.

Each arena and plate brick starts with a uniform random 3D rotation. The arm holds its home pose for two simulated seconds while the bricks settle. Recording starts at simulation time zero relative to the end of settling. The metadata stores the spawn orientation and settled pose. The planner uses the settled face for a vertical grasp and rejects moving bricks and targets tilted more than 15° from a face-down pose. It uses a vertical grasp, lifts the brick, holds it at inspection, moves it to the plate, opens the jaw, and withdraws. It uses the near side of the blue plate. Inspection decisions are external to this project. The scripts collect demonstrations. Policy training is a later step.

## Simulated masks

New planner and simulated teleop recordings include `side_mask`, `overhead_mask`, and `wrist_mask` in the raw HDF5 file. Each pixel identifies one visible object. Each brick and plate has its own ID. Export with `--include-masks` when you need the masks alongside the RGB frames. Existing recordings without masks still work with the default policy export. [ID table and export command](RECORDING.md#export-simulation-masks)

![Simulated RGB images and color-coded object masks at inspection](mask-preview.png)

The preview uses a display palette. The stored pixels are integer IDs. To prepare a color control video for Cosmos, map the IDs through one fixed palette for every frame and camera. Keep frame order and timing identical to the RGB video.

## Local checks

The GPU test uses an RTX 3070 with one environment at 160 × 120. The camera comparison shows the inspection pose with and without direct sunlight. [Recorded camera views](camera-views.jpg)

Two planner demonstrations passed the local physics check. Seed 0 moved a yellow 2-2-2 brick to a green plate under a studio dome. Seed 11 moved an orange 4-2-1 brick to a light blue plate under the university workshop dome. Each run saved 66 pick frames and 61 place frames. A separate run replayed the leader targets through sim teleop. It checked the pause and resume controls with sunlight off. The physical station and multi-environment cloud run still need hardware checks.

The local test files are in `src/data-collect/captures/local-check/`. The exported LeRobot datasets are in `src/data-collect/datasets/local-check/pick/` and `src/data-collect/datasets/local-check/place/`. Git ignores these outputs.

For the CPU tests, use a Python environment with pytest, OpenUSD, NumPy, SciPy, h5py, OpenCV, and the export version of LeRobot. Run the tests from the repository root.

```bash
python -m pytest -q src/data-collect
```
