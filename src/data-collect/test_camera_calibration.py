import json
from pathlib import Path

import cv2
import camera_calibration
import numpy as np
import pytest
from camera_calibration import load_camera_calibration, render_projection, scale_intrinsics
from collect import options
from scipy.spatial.transform import Rotation

EXAMPLE = Path(__file__).resolve().parents[1] / "classic" / "sim-calibration.json"


def test_inspection_point_stays_close_to_the_calibrated_axis():
    path = EXAMPLE.parents[2] / "calibrations" / "station" / "local-cameras.json"
    camera = load_camera_calibration(path)["side"]
    points = []
    for seed in range(24):
        point = camera_calibration.inspection_point(seed, camera["pos"], camera["quat_wxyz"])
        points.append(point)
        rotation = Rotation.from_quat(np.roll(camera["quat_wxyz"], -1))
        right, up, back = rotation.inv().apply(point - camera["pos"])
        assert 0.050 <= -back <= 0.070
        assert abs(right) <= 0.004 and abs(up) <= 0.004
    assert np.ptp(points, axis=0).max() > 0.010


def test_classic_calibration_uses_table_and_gripper_frames():
    classic = json.loads(EXAMPLE.read_text())["cameras"]
    cameras = load_camera_calibration(EXAMPLE)
    for name, source in [("side", "inspection"), ("overhead", "overview"), ("wrist", "wrist")]:
        expected = np.array(classic[source]["parent_from_camera"])
        offset = [0, 0, 0] if name == "wrist" else [-0.0157608, 0.0207909, 0.0324817]
        np.testing.assert_allclose(cameras[name]["pos"], expected[:3, 3] + offset)
        w, x, y, z = cameras[name]["quat_wxyz"]
        axes = Rotation.from_quat([x, y, z, w]).as_matrix()
        np.testing.assert_allclose(axes, expected[:3, :3] * [1, -1, -1], atol=1e-8)
        assert cameras[name]["intrinsics"] == classic[source]["intrinsics"]


def test_cli_uses_native_sizes_with_independent_overrides(tmp_path):
    doc = json.loads(EXAMPLE.read_text())
    doc["cameras"]["overview"]["size"] = [1280, 720]
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(doc))
    base_args = ["--output", str(tmp_path)]
    calibrated = [*base_args, "--calibration", str(path)]
    assert options(["planner", *base_args]).camera_sizes == dict.fromkeys(
        ("side", "overhead", "wrist"), (160, 120)
    )
    assert options(["planner", *calibrated]).camera_sizes == {
        "side": (640, 480), "overhead": (1280, 720), "wrist": (640, 480),
    }
    args = options(["sim-teleop", *calibrated, "--leader-port", "test", "--leader-id", "test",
                    "--width", "320", "--wrist-width", "160"])
    assert args.camera_sizes == {
        "side": (320, 480), "overhead": (320, 720), "wrist": (160, 480),
    }


def test_cli_rejects_invalid_parent_before_launch(tmp_path, capsys):
    doc = json.loads(EXAMPLE.read_text())
    doc["cameras"]["wrist"]["parent"] = "base"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        options(["planner", "--output", str(tmp_path), "--calibration", str(path)])
    assert exc.value.code == 2
    assert "Camera wrist must have parent gripper" in capsys.readouterr().err


def test_output_projection_matches_resized_distorted_calibration():
    width, height = 80, 60
    intrinsics = scale_intrinsics([400, 380, 330, 225], (640, 480), (width, height))
    np.testing.assert_allclose(intrinsics, [50, 47.5, 40.8125, 27.6875])
    distortion = np.array([0.06, -0.02, 0.001, 0.002, 0.003])
    focal, pixel_map = render_projection(intrinsics, distortion, width, height)
    assert np.all(pixel_map >= -1e-5)
    assert np.all(pixel_map <= [width - 1 + 1e-5, height - 1 + 1e-5])
    rays_xy = (pixel_map.reshape(-1, 2) - [(width - 1) / 2, (height - 1) / 2]) / focal
    rays = np.column_stack((rays_xy, np.ones(len(rays_xy))))
    fx, fy, cx, cy = intrinsics
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    pixels = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)[0]
    v, u = np.indices((height, width))
    np.testing.assert_allclose(pixels.reshape(-1, 2), np.c_[u.ravel(), v.ravel()], atol=1e-5)
