# Station camera calibration (2026-12-05)

The real station's camera and arm calibration for the `classic` pipeline (`src/classic`, on branch `add-classic`). It puts the two RealSense D415 tripod cameras, the robot base and the wrist camera into one 3D frame: the **SO-101 base frame**, in metres.

**Use these files as they are.** Only recalibrate if a camera mount, the board, the robot base or the wrist camera focus moves. The two files belong together.

| File | What it is |
|---|---|
| `local-cameras.json` | Camera calibration: intrinsics, distortion and 4×4 pose for each camera, plus the native RealSense streams. |
| `local-station.toml` | Station config with the real hardware values: port, robot id, camera serials, wrist device, and the **fitted joint zero offsets**. |
| `tools/` | The scripts that produced the calibration and the 36 raw wrist views (joint angles + detected board corners). |

## Simulated camera views

The `simulation` entries in `local-cameras.json` fit the fixed views to the station photo from 2026-12-05. The Isaac collector applies each rotation vector in degrees in the camera's local right/down/forward frame. The inspection entry also scales the horizontal focal length to match the framing of the wide recording. These values are visual estimates from the tape and plates. The real robot uses the measured poses and intrinsics.

## Results

Camera positions in the robot base frame (metres):

| Camera | Serial / device | Position (x, y, z) | Parent frame |
|---|---|---|---|
| overview D415 | 243622063627 | (0.509, 0.024, 0.424) | base |
| inspection D415 | 243722061698 | (0.280, 0.279, 0.103) | base |
| wrist USB camera | `/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0` | (−0.003, 0.052, −0.060) | gripper |

- Wrist reprojection RMS 0.18 px; board position agreement across the 36 views within 7.1 mm (the repo's check allows 12 mm).
- The inspection camera sees the board at a grazing angle (12 corners), so its pose is the least certain. Check it against a known point.
- Fitted joint zero offsets, in `local-station.toml`: `zero_deg = [-1.15, -7.03, 5.27, 1.3, -0.05]` (pan, lift, elbow, wrist flex, wrist roll; degrees). Lift and elbow include gravity sag at long reach. These change the commanded arm positions too, so always use this `local-station.toml` with this calibration.

## How it was made

- ChArUco board 10×7 squares, 25 mm squares, 18 mm markers, `DICT_6X6_250`, taped to the table. It must not move during calibration.
- The repo's `classic.calibrate --backend real` needs a person to hand-pose a limp arm. Instead `tools/big_calib.py` kept torque on and drove the follower itself:
  - 36 views aimed across the whole board, half at its far end (up to 37 cm from the base);
  - camera 12–32 cm high, tilted up to 40°;
  - joint spans: pan 67°, lift 97°, elbow 118°, wrist flex 55°, roll 135°;
  - every pose and path checked in MuJoCo for ≥35 mm table clearance, self-collision, joint limits, and a 12 cm no-go zone around the inspection camera;
  - 0.35 rad/s, via a raised safe pose; starts and ends in the folded home pose.
- With the wide motions, the board estimates disagreed by 13.2 mm. `tools/refine.py` fitted the five joint zero offsets, the wrist mount and the board pose to all 1251 corners, bringing it down to 5.7 mm. `tools/finalize.py` then re-ran the repo's own `solve()` with the offsets and captured the tripod cameras (no arm motion).

## Use

On branch `add-classic`, copy both files into `src/classic/` (both names are gitignored there), then:

```bash
cp calibrations/station/local-cameras.json calibrations/station/local-station.toml src/classic/
.venv/bin/python -m classic --config src/classic/local-station.toml --backend real --calibration src/classic/local-cameras.json --capture /tmp/station-frames
```

Prerequisites:
- the follower motor calibration from `calibrations/stable/` must be installed in the LeRobot cache as id `follower`;
- no Physical AI Studio teleop or recording session may be open, because it holds the arm ports and all cameras.

Before the first physical sort, check one known table point.

## Re-running

Run from `src/` on `add-classic` with the files above in place; the scripts read `classic/local-station.toml`.
1. `big_calib.py --dry /dev/null` plans without moving.
2. `big_calib.py <out.json>` runs it and writes `<out.json>.samples.json`.
3. `refine.py <samples> <out.npz>` fits the offsets.
4. Put the offsets into `zero_deg`.
5. `finalize.py <samples> <final.json> <out.npz>` produces the final file.

Note that `big_calib.py` uses `../local-cameras.json` for its first board estimate.

**Safety:** someone must be ready to pull the follower's power. If you need to stop a run, use `kill -9`, so the cleanup step doesn't move the arm.
