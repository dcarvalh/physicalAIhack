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


def valid_transform(pose):
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return False
    r = pose[:3, :3]
    return (np.allclose(pose[3], [0, 0, 0, 1])
            and np.allclose(r.T @ r, np.eye(3), atol=1e-5) and np.linalg.det(r) > 0)


def valid_lens(entry):
    if not isinstance(entry, dict):
        return False
    k = np.asarray(entry.get("intrinsics"), dtype=float)
    size = entry.get("size")
    distortion = np.asarray(entry.get("distortion"), dtype=float)
    return (k.shape == (4,) and np.isfinite(k).all() and min(k[:2]) > 0
            and isinstance(size, list) and len(size) == 2
            and all(type(x) is int and x > 0 for x in size)
            and distortion.shape == (5,) and np.isfinite(distortion).all())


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
        if (entry["parent"] != ("gripper" if wrist else "base")
                or not valid_transform(pose) or not valid_lens(entry)):
            raise ValueError(f"Invalid calibration for {name}.")
        if "realsense" in entry:
            streams = entry["realsense"]
            if (wrist or not isinstance(streams, dict)
                    or not valid_transform(np.asarray(streams.get("color_from_depth"), dtype=float))
                    or not all(valid_lens(streams.get(key))
                               and isinstance(streams[key].get("distortion_model"), str)
                               for key in ("color", "depth"))):
                raise ValueError(f"Invalid RealSense calibration for {name}.")
        if not wrist:
            pose = world_base @ pose
        xyz = pose[:3, 3]
        cameras[name] = replace(cfg.cameras[name], xyz=xyz.tolist(),
                                target=(xyz + pose[:3, 2]).tolist(), up=(-pose[:3, 1]).tolist())
    return replace(cfg, cameras=cameras, calibration=entries)
