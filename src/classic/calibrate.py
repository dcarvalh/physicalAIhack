"""Calibrate the station from a fixed ChArUco board and measured joint poses."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import matrix, transform, valid_transform
from .config import DEFAULT_STATION, load

BOARD = cv2.aruco.CharucoBoard((10, 7), .025, .018,
                               cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
DETECTOR = cv2.aruco.CharucoDetector(BOARD)


def corners(image):
    xy, ids, _, _ = DETECTOR.detectBoard(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    if ids is None or len(ids) < 8 or BOARD.checkCharucoCornersCollinear(ids):
        return None
    return BOARD.getChessboardCorners()[ids.ravel()], xy


def camera_entry(parent, pose, size, k, distortion):
    return dict(parent=parent, parent_from_camera=pose.tolist(), size=list(size),
                intrinsics=[k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
                distortion=np.asarray(distortion).flatten().tolist())


def tripod_pose(name, points, uv, k, base_board):
    if points is None:
        raise ValueError("Too few visible board corners.")
    ok, v, p = cv2.solvePnP(points, uv, k, None)
    if not ok or p[2].item() <= 0:
        raise ValueError(f"Cannot estimate the board pose for {name}.")
    projected = cv2.projectPoints(points, v, p, k, None)[0]
    error = np.sqrt(np.mean(np.sum((uv - projected)**2, axis=2)))
    if not np.isfinite(error) or error > 1.5:
        raise ValueError(f"Poor board fit for {name}. Check its image.")
    camera_from_board = transform(cv2.Rodrigues(v)[0], p)
    if not valid_transform(camera_from_board):
        raise ValueError(f"Invalid board pose for {name}.")
    return base_board @ np.linalg.inv(camera_from_board)


def solve(samples, size, tripods, sim, inspection_camera):
    hands, objects, pixels = zip(*samples)
    # The simulated lens is ideal. Estimate radial and tangential terms on hardware.
    flags = cv2.CALIB_FIX_K3
    if sim:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    rms, k, dist, rv, tv = cv2.calibrateCamera(objects, pixels, size, None, None, flags=flags)
    rotations = [h[:3, :3] for h in hands]
    translations = [h[:3, 3] for h in hands]
    motion = Rotation.from_matrix([rotations[0].T @ r for r in rotations]).as_rotvec()
    if np.linalg.svd(motion, compute_uv=False)[1] < .25:
        raise ValueError("Use different wrist angles about at least two axes.")
    r, t = cv2.calibrateHandEye(rotations, translations, rv, tv, method=cv2.CALIB_HAND_EYE_PARK)
    mount = transform(r, t)
    boards = np.array([h @ mount @ transform(cv2.Rodrigues(v)[0], p)
                       for h, v, p in zip(hands, rv, tv)])
    if not np.isfinite(boards).all() or not np.isfinite(rms) or rms > 1.5:
        raise ValueError("Poor wrist calibration. Check the board and take new views.")
    centers = boards[:, :3, 3]
    mean_r = Rotation.from_matrix(boards[:, :3, :3]).mean()
    base_board = transform(mean_r.as_matrix(), centers.mean(axis=0))
    spread = np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()
    angles = (mean_r.inv() * Rotation.from_matrix(boards[:, :3, :3])).magnitude()
    print(f"Wrist RMS {rms:.2f} px. Maximum board position deviation {1000*spread:.1f} mm.")
    if spread > .012 or max(angles) > np.deg2rad(4):
        raise ValueError("Board poses disagree. Check the motor mapping and repeat with a fixed board.")
    entries = {"wrist": camera_entry("gripper", mount, size, k, dist)}
    for name, (points, uv, frame_size, intrinsics) in tripods.items():
        k = matrix(intrinsics)
        try:
            pose = tripod_pose(name, points, uv, k, base_board)
        except (ValueError, cv2.error) as exc:
            if name != inspection_camera:
                raise
            print(f"Warning: {name} is using identity extrinsics. {exc}")
            pose = np.eye(4)
        entries[name] = camera_entry("base", pose, frame_size, k, np.zeros(5))
    return entries


def sim_views(motion):
    rng = np.random.default_rng(7)
    for attempt in range(1, 241):
        target = motion.station.joints()
        target[:5] = rng.uniform([-.40, -1.25, -.35, 1.25, -1.4],
                                 [.40, -.05, .85, 1.65, 1.4])
        label = f"wrist candidate {attempt}"
        raised_target = motion.raise_wrist(target, label)
        if raised_target is not None and motion.move(raised_target, label):
            yield


def manual_views():
    while True:
        input("Hold the arm still with the board in the wrist view. Press Enter to sample. ")
        yield


def inspect_sim_pose(station):
    if station.viewer:
        if not station.viewer.is_running():
            raise RuntimeError("The calibration viewer closed.")
        station.viewer.sync()
        input("Inspect this pose in the viewer. Press Enter in the terminal to continue. ")


def collect(station, sim):
    if sim:
        from .calibration_motion import CalibrationMotion
        from .scene import HOME

        motion = CalibrationMotion(station)
        target = HOME.copy()
        target[0] = 1.5
        motion.move(target, "tripod capture", required=True)
        inspect_sim_pose(station)
    else:
        input("Move the supported arm clear of the tripod views. Press Enter when still. ")
    tripods = {}
    for name in station.cfg.cameras.keys() - {"wrist"}:
        while True:
            frame = station.capture(name)
            match = corners(frame.rgb)
            if match is not None or name == station.cfg.inspection_camera:
                break
            if sim:
                raise ValueError(f"Cannot see the simulated board from {name}.")
            input(f"Too few board corners in {name}. Clear the view and press Enter. ")
        points, uv = match if match is not None else (None, None)
        tripods[name] = (points, uv, frame.rgb.shape[1::-1], frame.intrinsics)
    samples = []
    views = sim_views(motion) if sim else manual_views()
    for _ in views:
        before = station.gripper_in_base()
        frame = station.capture("wrist")
        hand = station.gripper_in_base()
        if not np.allclose(before, hand, atol=.005):
            print("Arm moved during exposure. Try again.")
            continue
        match = corners(frame.rgb)
        if match is None:
            if not sim:
                print("Too few corners. Aim the wrist camera at the board.")
            continue
        samples.append((hand, *match))
        print(f"Wrist view {len(samples)}/18 with {len(match[0])} corners.")
        if sim:
            inspect_sim_pose(station)
        if len(samples) == 18:
            entries = solve(samples, frame.rgb.shape[1::-1], tripods, sim, station.cfg.inspection_camera)
            for name in tripods:
                entries[name]["realsense"] = station.realsense_calibration(name)
            return entries
    raise ValueError("Too few valid simulated wrist views.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STATION)
    parser.add_argument("--backend", choices=["sim", "real"])
    parser.add_argument("--view", action="store_true",
                        help="Play simulated moves and pause at each accepted capture pose.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load(args.config)
    backend = args.backend or cfg.backend
    if args.view and backend != "sim":
        parser.error("--view requires --backend sim.")
    if backend == "sim":
        if not args.view:
            os.environ.setdefault("MUJOCO_GL", "egl")
        from .sim import Sim

        board = BOARD.generateImage((1000, 700))
        with Sim(replace(cfg, items=[]), view=args.view, board_png=cv2.imencode(".png", board)[1].tobytes()) as station:
            entries = collect(station, True)
    elif backend == "real":
        from .hardware import Hardware

        input("Support the arm before connection. Press Enter when ready. ")
        with Hardware(cfg, calibrating=True) as station:
            station.arm.bus.disable_torque()
            entries = collect(station, False)
    else:
        parser.error("Select the sim or real backend.")
    args.output.write_text(json.dumps(dict(version=1, cameras=entries), indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
