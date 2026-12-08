"""Estimate a box pose from calibrated RGB-D images. All poses use the world frame."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import Item


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray | None
    intrinsics: tuple[float, float, float, float]
    origin: np.ndarray
    axes: np.ndarray


@dataclass
class Pose:
    center: np.ndarray
    axes: np.ndarray


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue in degrees [0, 360), saturation and value in [0, 1], for RGB in any unit."""
    rgb = np.asarray(rgb, dtype=float)
    high, low = rgb.max(axis=-1), rgb.min(axis=-1)
    span = high - low
    r, g, b = np.moveaxis(rgb, -1, 0)
    safe = np.where(span > 0, span, 1)
    hue = np.where(
        high == r, (g - b) / safe, np.where(high == g, 2 + (b - r) / safe, 4 + (r - g) / safe)
    )
    hue = np.where(span > 0, (60 * hue) % 360, 0.0)
    sat = np.where(high > 0, span / np.where(high > 0, high, 1), 0.0)
    return hue, sat, high


def color_mask(image: np.ndarray, item: Item) -> np.ndarray:
    """Match hue within the item's tolerance and skip pale or dark pixels.

    Grey tables, white paper and black tape have little saturation, so they never match.
    """
    hue, sat, val = hsv(image.astype(float) / 255.0)
    ref = float(hsv(np.asarray(item.rgb, dtype=float))[0])
    diff = np.abs((hue - ref + 180) % 360 - 180)
    return (diff < item.hue_tol_deg) & (sat >= item.min_saturation) & (val >= 0.12)


def cloud(frame: Frame, item: Item) -> np.ndarray:
    if frame.depth is None:
        raise ValueError("Pose estimation needs a depth image.")
    mask = ndimage.binary_erosion(color_mask(frame.rgb, item))
    row, col = np.where(mask & np.isfinite(frame.depth) & (frame.depth > 0))
    z = frame.depth[row, col]
    fx, fy, cx, cy = frame.intrinsics
    pts = np.column_stack(((col - cx) * z / fx, (row - cy) * z / fy, z))
    return pts @ frame.axes.T + frame.origin


def top_face(item: Item, pts: np.ndarray) -> Pose:
    """Fit the upper plane and its rectangular boundary. Allow a tilted plate."""
    rng = np.random.default_rng(42)
    sample = pts[rng.choice(len(pts), min(1800, len(pts)), replace=False)]
    # Sample enough triangles to find the deck even when a side view dominates the cloud.
    triangles = sample[rng.integers(len(sample), size=(256, 3))]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
    normals *= np.sign(normals[:, 2:3])
    valid = normals[:, 2] > 0.8
    if not valid.any():
        raise ValueError(f"No upper face for {item.name}.")
    normals = normals[valid]
    heights = np.sum(triangles[valid, 0] * normals, axis=1)
    votes = (np.abs(sample @ normals.T - heights) < 0.0012).sum(axis=0)
    k = votes.argmax()
    projection = pts @ normals[k]
    height = heights[k]
    if item.stud_height:
        # The deck spans the full footprint. The stud tips lie above it.
        height = np.percentile(projection, 98) - item.stud_height
    face = pts[np.abs(projection - height) < 0.0012]
    if len(face) < 20:
        raise ValueError(f"Too few upper face points for {item.name}.")
    mean = face.mean(axis=0)
    _, _, vectors = np.linalg.svd(face - mean, full_matrices=False)
    z = vectors[-1] * np.sign(vectors[-1, 2])
    u = vectors[0]
    v = np.cross(z, u)
    xy = (face - mean) @ np.column_stack((u, v))
    # Fit the outline in the measured plane. The longest side sets the first axis.
    best_area = np.inf
    for angle in np.linspace(0, np.pi / 2, 91, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        basis = np.array([[c, -s], [s, c]])
        coords = xy @ basis
        lo, hi = np.percentile(coords, [0.25, 99.75], axis=0)
        extent = hi - lo
        area = extent.prod()
        if area < best_area:
            best_area = area
            long_side = int(np.argmax(extent))
            axis_index = long_side if item.size[0] >= item.size[1] else 1 - long_side
            x = np.column_stack((u, v)) @ basis[:, axis_index]
            offset = basis @ ((hi + lo) / 2)
            center = (
                mean + u * offset[0] + v * offset[1] - z * (item.size[2] / 2 - item.stud_height)
            )
    return Pose(center, np.column_stack((x, np.cross(z, x), z)))


def register_box(item: Item, pts: np.ndarray) -> Pose:
    """Refine the face fit by matching observed surfaces to a known box."""
    start = top_face(item, pts)
    half = np.array(item.size) / 2
    # Fit the deck and side walls below the studs.
    if item.stud_height:
        z = (pts - start.center) @ start.axes[:, 2]
        pts = pts[z < half[2] - item.stud_height + 0.001]
    half[2] -= item.stud_height / 2
    sample = pts[:: max(1, len(pts) // 1800)]

    def residual(delta: np.ndarray) -> np.ndarray:
        axes = Rotation.from_rotvec(delta[3:]).as_matrix() @ start.axes
        local = (sample - start.center - delta[:3]) @ axes
        local[:, 2] += item.stud_height / 2
        d = np.abs(local) - half
        return np.linalg.norm(d.clip(min=0), axis=1) + d.max(axis=1).clip(max=0)

    fit = least_squares(
        residual,
        np.zeros(6),
        loss="soft_l1",
        f_scale=0.001,
        bounds=([-0.01] * 3 + [-0.25] * 3, [0.01] * 3 + [0.25] * 3),
    )
    return Pose(start.center + fit.x[:3], Rotation.from_rotvec(fit.x[3:]).as_matrix() @ start.axes)


ESTIMATORS: dict[str, Callable[[Item, np.ndarray], Pose]] = {"plane": top_face, "box": register_box}


def estimate(method: str, item: Item, frames: Sequence[Frame]) -> Pose:
    if ":" in method:
        module, function = method.split(":", 1)
        return getattr(import_module(module), function)(item, frames)
    if method not in ESTIMATORS:
        raise ValueError(f"Unknown pose estimator {method!r}.")
    pts = np.concatenate([cloud(frame, item) for frame in frames])
    if len(pts) < 25:
        raise ValueError(f"Too few depth pixels for {item.name}.")
    return ESTIMATORS[method](item, pts)
