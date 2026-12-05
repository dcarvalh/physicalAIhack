"""Cut the same square around the held brick in every inspection frame.

Works with the classic sorter's Frame (rgb, depth, intrinsics, origin, axes): axes columns are the camera's
optical x (right), y (down), z (forward) in world coordinates, origin is the optical centre.
"""

from __future__ import annotations

import cv2
import numpy as np


def project(point_world, origin, axes, intrinsics) -> tuple[float, float, float]:
    """World point -> (u, v, depth) in pixels / metres."""
    p = np.asarray(axes, float).T @ (np.asarray(point_world, float) - np.asarray(origin, float))
    if p[2] <= 1e-6:
        raise ValueError("The inspection point is behind the inspection camera.")
    fx, fy, cx, cy = intrinsics
    return fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy, float(p[2])


def box_for(frame, centre_world, half_size_m: float) -> tuple[int, int, int, int]:
    """Square pixel box [x, y, w, h] covering +-half_size_m around centre_world."""
    u, v, z = project(centre_world, frame.origin, frame.axes, frame.intrinsics)
    half = half_size_m * max(frame.intrinsics[0], frame.intrinsics[1]) / z
    s = max(8, int(round(2 * half)))
    return int(round(u - s / 2)), int(round(v - s / 2)), s, s


def cut(image: np.ndarray, box, size: int) -> np.ndarray:
    """Crop box (clamped, padded with edge pixels if it leaves the image) and resize to size x size."""
    x, y, w, h = (int(b) for b in box)
    H, W = image.shape[:2]
    pad = max(0, -x, -y, x + w - W, y + h - H)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x, y = x + pad, y + pad
    c = image[y:y + h, x:x + w]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def inspection_crop(frame, cfg: dict) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """RGB crop of the held brick and the pixel box used."""
    c = cfg["crop"]
    box = tuple(c["box"]) if c.get("box") else box_for(frame, c["inspection_xyz"], c["half_size_m"])
    return cut(frame.rgb, box, int(c["size"])), box
