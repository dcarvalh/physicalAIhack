"""Sample camera mount, lens, and RGB sensor changes for one episode."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera_calibration import render_projection


def sample_camera(seed, name, pos, quat, intrinsics, distortion, size, render_focal):
    camera_id = {"overhead": 1, "wrist": 2}[name]
    rng = np.random.default_rng([seed, 370, camera_id])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_quat(np.roll(quat, -1))
    rotation *= Rotation.from_rotvec(axis * np.deg2rad(rng.uniform(-10, 10)))
    direction = rng.normal(size=3)
    pos = np.asarray(pos) + direction / np.linalg.norm(direction) * rng.uniform(0, 0.004)
    lens = np.array(intrinsics, dtype=float)
    lens[:2] *= rng.uniform(0.994, 1.006, 2)
    lens[2:] += rng.uniform(-0.5, 0.5, 2)
    fitted_focal, pixels = render_projection(lens, distortion, *size)
    center = (np.maximum(np.array(size, dtype=np.float32), 2) - 1) / 2
    # All stations render with the same focal length for each tiled view.
    if pixels is None:
        u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        pixels = np.stack((u, v), axis=-1)
    pixel_map = (pixels - center) * (render_focal / fitted_focal) + center
    exposure = float(rng.uniform(-0.12, 0.12))
    balance = [float(rng.uniform(0.975, 1.025)), 1.0, float(rng.uniform(0.975, 1.025))]
    gains = 2 ** exposure * np.array(balance)
    lut = np.uint8(np.clip(np.rint(np.arange(256)[:, None] * gains), 0, 255))
    sensor = dict(exposure_ev=exposure, white_balance_rgb=balance, noise_peak_dn=2)
    noise_seed = [seed, 371, camera_id]
    return (pos.tolist(), np.roll(rotation.as_quat(), 1).tolist(), lens.tolist(),
            sensor, (pixel_map.astype(np.float32), lut.reshape(256, 1, 3), noise_seed))


def sensor_rgb(image, transform, frame):
    pixel_map, lut, noise_seed = transform
    pixels = cv2.remap(image, pixel_map, None, cv2.INTER_LINEAR)
    pixels = cv2.LUT(pixels, lut)
    rng = np.random.default_rng([*noise_seed, frame])
    noise = rng.integers(-2, 3, size=pixels.shape, dtype=np.int8)
    return cv2.add(pixels, noise, dtype=cv2.CV_8U)
