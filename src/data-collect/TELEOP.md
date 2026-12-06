# Record with an SO-101 leader

Use one calibrated leader for each run. For a simulated follower, use the simulator command in [README.md](README.md) with `--leader-port` and `--leader-id`. The simulator supplies the follower state and camera images.

In simulation, the default task is `pick`. Press `s` to start. Hold the selected brick at the inspection point and press `i` to save. The simulator checks that the brick center is within 16 mm of the point and that each other brick stayed within 12 mm of its starting position. A failed check discards the episode. The final row contains the observation after the last command and repeats that hold command.

For the full simulated cycle, add `--task pick-place` and use the key table below. For a real follower, use the procedure below.

## Set up the real station

1. With the station supervisor, secure both arms to the bench. Set both arms to the same rest pose and clear the follower's work area. Keep the motor power switch within reach. The `x` key discards data. Use the motor power switch if you must stop motion immediately.
2. Use the LeRobot calibration ID and serial port for each arm. The program checks each saved motor calibration against the connected device. For the workshop image, mount the LeRobot calibration directory from the host. Use the same LeRobot environment that holds the calibration. [Workshop calibration instructions](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/docker/README.md)
3. Point one D415 at the station from the side. Point the other D415 down at the table. Mount the USB RGB camera on the wrist. Use `rs-enumerate-devices -s` to identify the two D415 serial numbers. Use `v4l2-ctl --list-devices` to find the USB camera's capture device. Use `/dev/serial/by-id/` paths for the arms and `/dev/v4l/by-id/` for the wrist when available.
4. Install `h5py`, `pyrealsense2`, NumPy, OpenCV, and LeRobot with the `feetech` extra in the capture environment. Attach the USB devices to the container if you use the workshop image. The LeRobot driver uses normalized positions for both arms. The first five joints use −100 to 100. The jaw uses 0 to 100.

## Capture a demonstration

From the repository root, set the seven environment variables in the example to your device IDs, ports, and serial numbers. Select the brick color and the destination plate color. Run one command for each demonstration. The command connects to the hardware.

```bash
python src/data-collect/teleop.py --output src/data-collect/captures --fps 15 \
  --brick-color red --plate-color green \
  --leader-port "$LEADER_PORT" --leader-id "$LEADER_ID" \
  --follower-port "$FOLLOWER_PORT" --follower-id "$FOLLOWER_ID" \
  --side-serial "$SIDE_D415" --overhead-serial "$OVERHEAD_D415" \
  --wrist-device "$WRIST_CAMERA"
```

Use `--inspection-camera side` or `--inspection-camera overhead` to identify the inspection view. Add `--inspection X Y Z` to record the measured inspection point in metres relative to the base. The terminal shows the brick color before pickup and the plate color when you start placement.

Keep the terminal in focus. Press one key at a time. Enter is unnecessary.

| Key | Action |
| --- | --- |
| `s` | Start the pick episode. Move the leader to grasp and lift the selected brick. |
| `i` | At the inspection point, end the pick episode. The follower holds the last target. Recording pauses. Keep the leader in this pose. |
| `r` | After inspection, start the place episode. Move the brick to the selected plate, release it, and withdraw the gripper. |
| `f` | After successful placement, save both stages. Support the real arm as needed before disconnect. Its driver releases motor torque on disconnect. |
| `x` | Discard the demonstration and disconnect. Use this key if a grasp fails or a brick falls. |

The controller stores the follower state and the three RGB views before each action. Each D415 supplies one additional depth image aligned to its own RGB image. Depth is in metres. A zero from a D415 means that the depth reading is missing. The USB camera supplies RGB. The cameras run independently. The stored time is the host time since the start of the pick stage at acquisition, in seconds. Use these times to check the actual capture rate.

The real driver limits each target to a change of five normalized units from the measured position per command. The action column contains the target that the driver sent. Move the leader slowly enough for the follower to track it.

The default image size is 640 × 480. Set `--width 160 --height 120` to match a local simulated run at that size. The D415 driver first requests the output size at 30 Hz. If this profile is unavailable, the driver requests 640 × 480. Set `--wrist-width` and `--wrist-height` for a different wrist image size. The wrist uses the requested size at 30 Hz if available and also falls back to 640 × 480. The recorder resizes images to the output size and uses nearest-neighbor sampling for depth. Set the same output dimensions and `--fps` for all runs that go into the same LeRobot export.

The raw file metadata contains the D415 serial numbers, depth scales, distortion parameters, and color intrinsics for the native and output resolutions. These intrinsics also apply to the aligned depth images.
