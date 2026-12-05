"""Use classic's optical camera calibration in the Isaac collector."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

CLASSIC_NAMES = {"side": "inspection", "overhead": "overview", "wrist": "wrist"}
# The workshop USD root rotates the base link by +90° about Z. In the table
# frame its base meshes have the classic base axes and this origin offset.
CLASSIC_BASE_IN_TABLE = np.array([-0.0157608, 0.0207909, 0.0324817])


def inspection_point(seed, camera_pos, camera_quat_wxyz, camera=None):
    """Sample a brick center near the camera axis in the table frame."""
    rng = np.random.default_rng([seed, 1])
    right, up = rng.uniform(-0.001, 0.001, 2)
    depth = rng.uniform(0.115, 0.135)
    if camera and "intrinsics" in camera:
        fx, fy, cx, cy = camera["intrinsics"]
        right += depth * ((camera["width"] - 1) / 2 - cx) / fx
        up -= depth * ((camera["height"] - 1) / 2 - cy) / fy
    rotation = Rotation.from_quat(np.roll(camera_quat_wxyz, -1))
    return camera_pos + rotation.apply([right, up, -depth])


def load_camera_calibration(path):
    doc = json.loads(path.read_text())
    entries = doc.get("cameras") if isinstance(doc, dict) else None
    if not isinstance(entries, dict) or doc.get("version") != 1:
        raise ValueError("Expected a classic version 1 camera calibration.")
    if set(entries) != set(CLASSIC_NAMES.values()):
        raise ValueError("Expected classic cameras inspection, overview, and wrist.")

    cameras = {}
    for name, classic_name in CLASSIC_NAMES.items():
        entry = entries[classic_name]
        parent = "gripper" if name == "wrist" else "base"
        if not isinstance(entry, dict) or entry.get("parent") != parent:
            raise ValueError(f"Camera {classic_name} must have parent {parent}.")
        try:
            pose = np.asarray(entry["parent_from_camera"], dtype=float)
            intrinsics = np.asarray(entry["intrinsics"], dtype=float)
            distortion = np.asarray(entry["distortion"], dtype=float)
            size = entry["size"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid pose or lens for camera {classic_name}.") from exc
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
        ):
            raise ValueError(f"Invalid pose for camera {classic_name}.")
        axes = pose[:3, :3]
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5) or np.linalg.det(axes) <= 0:
            raise ValueError(f"Invalid rotation for camera {classic_name}.")
        if (
            intrinsics.shape != (4,)
            or not np.isfinite(intrinsics).all()
            or min(intrinsics[:2]) <= 0
            or distortion.shape != (5,)
            or not np.isfinite(distortion).all()
            or not isinstance(size, list)
            or len(size) != 2
            or any(type(n) is not int or n < 1 for n in size)
        ):
            raise ValueError(f"Invalid size, intrinsics, or distortion for camera {classic_name}.")

        # Apply the photo fit in the local optical frame of the simulated camera.
        if "simulation" in entry:
            correction = entry["simulation"]
            try:
                delta = np.asarray(correction["rotation_vector_deg"], dtype=float)
                scale = float(correction.get("horizontal_focal_scale", 1.0))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid simulation correction for camera {classic_name}.") from exc
            if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid simulation correction for camera {classic_name}.")
            axes = axes @ Rotation.from_rotvec(np.deg2rad(delta)).as_matrix()
            intrinsics[0] *= scale

        # Classic stores right/down/forward optical axes. USD cameras use
        # right/up/back, so reverse the last two camera-local axes.
        rotation = Rotation.from_matrix(axes @ np.diag([1, -1, -1]))
        position = pose[:3, 3]
        if parent == "base":
            position = position + CLASSIC_BASE_IN_TABLE
        cameras[name] = {
            "pos": position.tolist(),
            "quat_wxyz": rotation.as_quat()[[3, 0, 1, 2]].tolist(),
            "size": tuple(size),
            "intrinsics": intrinsics.tolist(),
            "distortion": distortion.tolist(),
        }
    return cameras


def scale_intrinsics(intrinsics, source_size, output_size):
    """Scale focal lengths and principal point using pixel-center coordinates."""
    fx, fy, cx, cy = intrinsics
    sx, sy = np.divide(output_size, source_size)
    return [
        float(fx * sx), float(fy * sy),
        float((cx + 0.5) * sx - 0.5), float((cy + 0.5) * sy - 0.5),
    ]


def render_projection(intrinsics, distortion, width, height):
    """Map calibrated output pixels to a centered, square-pixel render."""
    fx, fy, cx, cy = intrinsics
    distorted = any(distortion)
    if (
        min(width, height) > 1
        and not distorted
        and fx == fy
        and cx == (width - 1) / 2
        and cy == (height - 1) / 2
    ):
        return fx, None
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    if distorted:
        import cv2

        pixels = np.stack((u, v), axis=-1).reshape(-1, 1, 2)
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        rays = cv2.undistortPointsIter(
            pixels, matrix, np.asarray(distortion), None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-7),
        ).reshape(height, width, 2)
        x, y = rays.transpose(2, 0, 1)
    else:
        x, y = (u - cx) / fx, (v - cy) / fy

    # Fit all output rays inside the source render. A one-pixel output axis
    # still needs two source pixels to sample an off-center ray.
    half_w, half_h = (max(2, width) - 1) / 2, (max(2, height) - 1) / 2
    extent = np.maximum(np.max(np.abs(x)) / half_w, np.max(np.abs(y)) / half_h)
    focal = 1 / np.maximum(1 / min(fx, fy), extent)
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("Calibration maps pixels outside a finite camera projection.")
    pixel_map = np.stack((x * focal + half_w, y * focal + half_h), axis=-1)
    return focal, pixel_map.astype(np.float32)
