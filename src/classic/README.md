# Sort colored bricks with the SO-101

The example picks a blue brick and a purple brick. The arm holds each brick in front of the inspection camera. A mock inspector marks blue as good and purple as bad. The arm puts blue on the green plate and purple on the red plate. It checks each placement before it starts the next pick.

## Run the simulation

From the repository root, set up a virtual environment with Python 3.11+ (`python3 -m venv .venv`, then `.venv/bin/pip install -e .`) and run these commands. The first command runs a complete sort. The second opens the viewer on a desktop. On Linux, headless rendering requires an OpenGL driver with EGL support.

```bash
.venv/bin/python -m classic
.venv/bin/python -m classic --view
```

To see what the cameras see at startup, save a capture. Each tripod camera supplies a color PNG, a depth array in metres, and a calibration file. The wrist camera supplies a color PNG and a calibration file. File names include the camera name. Use a new directory to keep an earlier capture.

```bash
.venv/bin/python -m classic --capture /tmp/classic-frames
.venv/bin/python -m classic --estimator box
```

## Calibrate the cameras

Use one flat ChArUco board with 10 × 7 **squares**, 25 mm square sides, 18 mm marker sides, and dictionary `DICT_6X6_250`. The printed grid measures 250 × 175 mm. Put it on the table where the overview and wrist cameras can see it. Keep the board and tripods fixed until calibration ends. The script finds the board pose.

If the inspection camera has too few visible corners or its board pose fit fails, calibration reports a warning and saves identity extrinsics for that camera.

Run these commands to calibrate the simulated station, then sort with the saved file. The repository also includes [a calibration from the default simulation](sim-calibration.json).

```bash
.venv/bin/python -m classic.calibrate --backend sim --output /tmp/sim-cameras.json
.venv/bin/python -m classic --calibration /tmp/sim-cameras.json
```

To inspect the calibration poses on a desktop, run:

```bash
.venv/bin/python -m classic.calibrate --backend sim --view --output /tmp/sim-cameras.json
```

The arm moves from home using MuJoCo's joint actuators. The viewer plays each move and pauses at the tripod capture and at each of the 18 accepted wrist poses. Press Enter in the terminal to advance or Ctrl+C to stop. To slow playback, lower `speed_rad_s` in a copy of the station config and pass it with `--config`.

For each wrist candidate, forward kinematics gives the table clearance of the moving arm, jaws, camera housing, and bracket. Below 20 mm of clearance, calibration raises the camera about 20 mm in world Z and keeps its orientation within 2° of the original target. The terminal prints the before and after clearances. Calibration skips candidates that fail the lift or clearance check.

Both simulation modes check each proposed joint path and monitor contacts during playback. The terminal names the parts when a candidate path is skipped or a move stops. The checks include the wrist camera housing and bracket against the arm and station. They use MuJoCo's convex mesh geometry and standard arm contact filters. The bracket and wrist pitch shell are exempt as a pair because their convex hulls overlap at the mount. Physical calibration uses hand positioning with motor torque disabled.

The simulation defaults to a 640 × 480 aligned D415 color and depth view. Simulated calibration reports matching pinhole intrinsics for both streams, using square pixels, a centered principal point, and the configured vertical field of view (42.5° by default). It saves an identity depth-to-color transform. Loading a calibration gives each stream its saved pinhole geometry and aligns simulated depth to color with the saved transform. Simulation produces ideal rectified images. [D415 color sensor specifications, table 3-18](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf#page=43)

## Change the station

Copy `src/classic/station.toml` to `src/classic/local-station.toml`. Pass `--config src/classic/local-station.toml` to use your copy.

| Setting | Effect |
| --- | --- |
| `[routes]` | Maps an inspection result to a plate name. Exchange `good = "green"` and `bad = "red"` by changing their values. |
| `[mock]` | Sets the inspection result for each brick. Two bricks can use one plate if it has enough space. |
| `[[items]]` | Sets the name, type, color, full side lengths, and initial pose of a brick or plate. Use a different saturated color for each object. |
| `robot_xyz`, `robot_rpy` | Set the pose of the robot base in the world frame. |
| `[cameras.NAME]` | Sets the optical center, a point on the center ray, the up direction, and the vertical field of view. For a fixed camera, including `stand_xy` adds a vertical post from the camera housing down through the table in the MuJoCo viewer. The wrist mount uses the gripper body frame. |
| `views`, `inspection_camera` | Select the depth views for pose estimation and the camera for inspection. |
| `order`, `sequence` | Set the brick order and the list of actions for each brick. |
| `inspection_xyz`, `hover_m`, `speed_rad_s` | Set the inspection position, pick lift height, and maximum commanded joint speed. |

Use metres for positions and lengths. The table surface is at world Z = 0. An item pose gives the center of its bounding box. `rpy` uses rotations about fixed X, Y, and Z axes, in degrees. RGB values range from 0 to 1. Both default bricks use `shape = "duplo_2x2x2"`. The mesh measures 31.8 × 31.8 × 23.75 mm, including the four studs. Set the center height to 11.875 mm to put an upright brick on the table. The RGB and depth cameras render the supplied mesh. MuJoCo uses its convex hull for contact, so this model supports side grasps and placement on a flat plate. It does not simulate stud connections. The mass remains an assumed 18 g. [2×2×2 source mesh](assets/duplo-brick-2-2-2.stl)

To add a transfer point, replace the top-level `sequence` value and add a waypoint table to the file. The example moves the held brick through `checkpoint` before inspection.

```toml
sequence = ["pick", "checkpoint", "inspect", "place"]

[waypoints]
checkpoint = [0.23, 0, 0.076]
```

## Change perception or inspection

Both supplied methods find colored pixels, remove one pixel at the mask edge, and combine the valid depth points from the selected cameras. `plane` fits the upper face and its rectangular outline. For the 2×2×2 brick it fits the deck 4.6 mm below the stud tips. `box` also fits the known box surface to the points. Each method returns the center and three orientation axes. A uniform rectangular face looks the same after a 180° turn. A square face also repeats after 90°. The grasp search uses equivalent orientations.

To test a different method, set `estimator = "my_module:estimate_pose"`. Put the module on the Python import path. The function receives an `Item` and a sequence of `Frame` objects. Return a `Pose(center, axes)` in world coordinates. Each **column** of `axes` is one object axis. A method can supply its own segmentation, for example a YOLO mask or a depth mask. Use the images, known dimensions, and calibration as inputs. The item fields `xyz` and `rpy` describe the initial simulation scene.

To use a real inspector, set `inspector = "my_module:inspect"`. Its signature is `inspect(brick, inspection_frame, wrist_frame) -> str`. Return a key from `routes`. The app takes these images while the arm holds the brick at the inspection point. The mock result comes from `[mock]`. [Frame and pose types](perception.py) · [Sort sequence](task.py)

## Connect the physical station

Use Python 3.12 for the repository's virtual environment and install the optional hardware dependencies. The adapter uses the LeRobot SO-101 follower, the RealSense Python SDK, and OpenCV. The commands below assume a calibrated follower and USB access.

```bash
uv pip install --python .venv/bin/python -e '.[hardware]'
cat src/classic/station.toml src/classic/hardware.example.toml > src/classic/local-station.toml
```

The last command creates or replaces the local station file. If you already have one, copy the hardware tables into it. Set the port, robot ID, camera serials, and wrist device. Check the five motor signs and offsets, the gripper endpoints, and the robot base pose. The hand-eye fit uses these values. A selected calibration file supplies the camera poses and intrinsics. You can omit the manual camera measurements in the hardware example when you use the file.

1. Have the station operator support the arm before connection. The calibration script disables motor torque for hand positioning. Keep the arm supported until it is at rest.
2. Run the calibration command below. Move the arm clear of both tripod views for their first image. Keep the board in place.
3. Take 18 wrist views. Change the distance, tilt, and wrist roll. Tilt around at least two axes and cover different parts of the image. Hold the arm still before you press Enter. The script reports the number of corners in each accepted view.
4. Read the wrist pixel error and the board position deviation. The script rejects a poor fit. After it saves the file, rest the arm and remove the board. Keep the camera mounts and wrist focus fixed.
5. Use the same station and calibration files for capture and sort. Check a known table point before the first physical sort. Have the station operator check the paths and stop control. The planner checks joint limits at waypoints. It has no obstacle avoidance. The sort starts by moving to its home pose.

```bash
.venv/bin/python -m classic.calibrate --config src/classic/local-station.toml --backend real --output src/classic/local-cameras.json
.venv/bin/python -m classic --config src/classic/local-station.toml --backend real --calibration src/classic/local-cameras.json --capture /tmp/station-frames
.venv/bin/python -m classic --config src/classic/local-station.toml --backend real --calibration src/classic/local-cameras.json
```

The JSON file stores each image size, the four pinhole parameters (`fx, fy, cx, cy`), distortion coefficients, and a 4 × 4 pose. The wrist pose uses the gripper frame. Each tripod pose uses the robot base frame. A tripod entry describes the rectified color stream with aligned depth. Its `realsense` field records the native `color` and `depth` stream sizes, intrinsics, distortion models and coefficients, and the 4 × 4 `color_from_depth` transform. That transform maps points from the depth optical frame to the color optical frame, with translation in metres. The wrist entry describes the USB camera lens. The pipeline corrects wrist lens distortion before inspection. Repeat calibration if you change a camera mount, lens setting, or capture resolution.

## Test and limits

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -v classic.test_calibration classic.test_sort classic.test_options
```

The tests cover camera poses, a tilted plate, assignments in both directions, two bricks on one plate, a missing color, and a custom inspector. The simulation also checks that the two jaws hold the brick after lift and at inspection. After release it checks jaw clearance, contact with the selected plate, the complete brick footprint, and residual speed.

The prototype assumes a clear table, separate bricks with a visible upper face, and known dimensions. The top-down grasp accepts a nearly level brick with a short side of 32 mm or less. Each tripod supplies ideal aligned RGB and metric depth in simulation. Stereo matching errors, missing depth on reflective surfaces, and physical motor behavior need tests at the station. [Architecture diagrams](ARCHITECTURE.md) · [Robot model and license](assets/so101/README.md)
