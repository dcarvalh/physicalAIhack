"""Read camera calibration. Transforms map optical coordinates into the parent frame."""

import json
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation


def transform(rotation, position):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.ravel(position)
    return result


def body_pose(data, name):
    body = data.body(name)
    return transform(body.xmat.reshape(3, 3), body.xpos)


def matrix(intrinsics):
    fx, fy, cx, cy = intrinsics
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def load_calibration(cfg, path):
    doc = json.loads(path.read_text())
    entries = doc["cameras"]
    if doc["version"] != 1 or set(entries) != set(cfg.cameras):
        raise ValueError("The calibration file must contain each station camera.")
    world_base = transform(Rotation.from_euler("xyz", cfg.robot_rpy, degrees=True).as_matrix(),
                           cfg.robot_xyz)
    cameras = {}
    for name, entry in entries.items():
        wrist = name == "wrist"
        pose = np.array(entry["parent_from_camera"], dtype=float)
        if pose.shape != (4, 4):
            raise ValueError(f"Expected a 4 × 4 pose for {name}.")
        r = pose[:3, :3]
        k = np.asarray(entry["intrinsics"])
        size = entry["size"]
        if (entry["parent"] != ("gripper" if wrist else "base")
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0
                or k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0
                or len(size) != 2 or not all(isinstance(x, int) and x > 0 for x in size)
                or len(entry["distortion"]) != 5 or not np.isfinite(entry["distortion"]).all()):
            raise ValueError(f"Invalid calibration for {name}.")
        if not wrist:
            pose = world_base @ pose
        xyz = pose[:3, 3]
        cameras[name] = replace(cfg.cameras[name], xyz=xyz.tolist(),
                                target=(xyz + pose[:3, 2]).tolist(), up=(-pose[:3, 1]).tolist())
    return replace(cfg, cameras=cameras, calibration=entries)
