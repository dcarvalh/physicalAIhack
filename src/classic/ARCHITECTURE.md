# Station design and implementation plan

One Python process owns the camera streams, the arm, and the sort sequence. The station file specifies the colors, dimensions, poses, and routes. Each brick has one color. Each plate has a different color. The mock inspector returns a configured result after it sees the held brick.

```mermaid
flowchart LR
  Cameras[Two RGB-D cameras] --> Frames[Aligned RGB and depth in metres]
  Frames --> Estimate[Estimate object pose]
  Estimate --> Task[Sort sequence]
  Wrist[Wrist RGB camera] --> Capture[Inspection capture]
  Frames --> Capture
  Capture --> Mock[Mock inspector]
  Mock --> Task
  Task --> IK[Five-joint grasp search and IK]
  IK --> Arm[Arm and gripper commands]
  Arm --> Station[MuJoCo or physical station]
  Station --> Cameras
  Station --> Wrist
```

1. Build the station and render all three camera views. Check aligned depth and the wrist mount.
2. Fit known rectangular shapes to colored depth points. Check the estimated center and axes against the simulated objects.
3. Search top-down grasps at the short sides. Check joint limits and pose error before each move. Close the jaws, lift the brick, and capture the inspection view.
4. Locate the assigned plate, release the brick, and check its final footprint. Run two bricks in one scene. Repeat with the plate assignments reversed.
5. Connect the same controller to RealSense streams and a calibrated SO-101. Keep the hardware calibration separate from simulated poses.

## Sort cycle

```mermaid
flowchart TD
    Start[Select the next brick] --> P[Estimate brick pose from RGB-D]
    P --> G[Test equivalent side grasps]
    G --> Lift[Approach, descend, close jaws, and lift]
    Lift --> Inspect[Move to inspection point and capture image]
    Inspect --> Decision[Get inspection result]
    Decision --> Plate[Find the assigned plate in fresh images]
    Plate --> Slot[Select a free slot on the plate]
    Slot --> Drop[Lower the brick, open the jaws, and retreat]
    Drop --> Check[Verify placement]
    Check -->|More bricks| Start
    Check -->|All placed| Done[Return sort results]
```

The motion solver uses the SO-101 joint limits and tool frame from MuJoCo for both backends. It tests all four side grasps for a square brick and two opposite grasps across the short side of a rectangular brick. For each direction it checks the approach, grasp, and inspection targets. The solver rejects a target if the position error exceeds 1.5 mm or the orientation error exceeds 0.03 rad. A failed stage ends the run and reports the reason.

The simulator sends only joint servo commands during a sort. Jaw contact and gravity move the free bricks. The simulator reads the final body state to verify a placement. Pose estimation uses rendered images. The physical backend uses live camera images for its placement check.

## Camera calibration

```mermaid
flowchart LR
    Board[Fixed board on table] --> Wrist[18 wrist images]
    Board --> Tripod[One color image per D415]
    Wrist --> Lens[Fit wrist lens and board poses]
    Joints[Measured joints at each exposure] --> FK[Gripper pose in base]
    FK --> HE[Hand-eye fit]
    Lens --> HE
    HE --> Mount[Wrist pose in gripper]
    Mount --> B[Board pose in base]
    FK --> B
    Lens --> B
    Tripod --> P[Fit board pose in each D415]
    K[D415 color intrinsics] --> P
    B --> D[D415 poses in base]
    P --> D
    Lens --> File[Calibration JSON]
    Mount --> File
    D --> File
    K --> File
    File --> Pipeline[Sort or capture]
```

Each matrix maps a point from the camera optical frame into its parent frame. The optical axes point right, down, and forward. Translation uses metres. During a sort, the station combines the robot base pose in the world with each D415 pose in the base. For the wrist, it combines the current gripper pose in the world with the saved wrist mount. Perception gets rectified images and their pinhole intrinsics.
