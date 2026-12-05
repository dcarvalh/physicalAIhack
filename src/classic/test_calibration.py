"""Check camera calibration collection and the simulated camera geometry."""

import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibrate import BOARD, collect
from .calibration import load_calibration, transform
from .calibration_motion import CalibrationMotion
from .config import load
from .hardware import Hardware
from .sim import Sim


class CalibrationTest(unittest.TestCase):
    def test_reads_native_realsense_profiles(self):
        station = Hardware.__new__(Hardware)
        pipe = Mock()
        station.streams = {"overview": (pipe, None, .001)}
        color, depth = Mock(), Mock()
        profile = pipe.get_active_profile.return_value
        profile.get_stream.side_effect = {"color": color, "depth": depth}.__getitem__
        color.as_video_stream_profile.return_value = color
        depth.as_video_stream_profile.return_value = depth
        color.get_intrinsics.return_value = SimpleNamespace(
            width=640, height=480, fx=617., fy=618., ppx=320., ppy=239.,
            coeffs=[.01, 0, 0, 0, 0], model="brown_conrady",
        )
        depth.get_intrinsics.return_value = SimpleNamespace(
            width=640, height=480, fx=590., fy=591., ppx=318., ppy=241.,
            coeffs=[0] * 5, model="none",
        )
        rotation = Rotation.from_euler("xyz", [1, 2, 3], degrees=True).as_matrix()
        translation = [.014, .001, -.002]
        depth.get_extrinsics_to.return_value = SimpleNamespace(
            rotation=rotation.flatten(order="F"), translation=translation,
        )
        sdk = SimpleNamespace(stream=SimpleNamespace(color="color", depth="depth"))

        with patch.dict("sys.modules", {"pyrealsense2": sdk}):
            streams = station.realsense_calibration("overview")

        self.assertEqual(streams["color"], dict(size=[640, 480], intrinsics=[617., 618., 320., 239.],
                                               distortion=[.01, 0, 0, 0, 0], distortion_model="brown_conrady"))
        self.assertEqual(streams["depth"]["intrinsics"], [590., 591., 318., 241.])
        depth.get_extrinsics_to.assert_called_once_with(color)
        np.testing.assert_allclose(streams["color_from_depth"], transform(rotation, translation))

    def test_sim_aligns_a_separate_depth_view(self):
        cfg = replace(load(), items=[])
        doc = json.loads(Path(__file__).with_name("sim-calibration.json").read_text())
        entry = doc["cameras"]["overview"]
        rotation = Rotation.from_euler("y", 5, degrees=True).as_matrix()
        entry["realsense"] = {
            "color": dict(size=[320, 240], intrinsics=[617., 617., 159.5, 119.5],
                          distortion=[0] * 5, distortion_model="none"),
            "depth": dict(size=[320, 240], intrinsics=[450., 455., 153., 115.],
                          distortion=[0] * 5, distortion_model="none"),
            "color_from_depth": transform(rotation, [.035, -.004, .025]).tolist(),
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            path.write_text(json.dumps(doc))
            cfg = load_calibration(cfg, path)
        with Sim(cfg) as station:
            frame = station.capture("overview")

        self.assertEqual(frame.rgb.shape, (480, 640, 3))
        self.assertEqual(frame.depth.shape, (480, 640))
        np.testing.assert_array_equal(frame.intrinsics, entry["intrinsics"])
        self.assertFalse(frame.rgb[:, :100].any())
        self.assertTrue(frame.rgb[240, 320].any())
        row, col = np.nonzero(frame.depth[290:410, 230:440])
        self.assertGreater(len(row), 5000)
        row += 290
        col += 230
        fx, fy, cx, cy = frame.intrinsics
        z = frame.depth[row, col]
        points = np.column_stack(((col - cx) * z / fx, (row - cy) * z / fy, z))
        height = points @ frame.axes[2] + frame.origin[2]
        self.assertLess(np.median(np.abs(height)), .002)

    def test_low_pose_is_raised_with_camera_aim_preserved(self):
        with Sim(replace(load(), items=[])) as station:
            motion = CalibrationMotion(station)
            target = np.array([.100, -.173, .581, 1.340, -.560, .5])
            original_clearance = motion.table_clearance(target)
            self.assertLess(original_clearance, .02)
            camera = motion.probe.body("wrist_camera_module")
            original_position = camera.xpos.copy()
            original_axes = camera.xmat.copy().reshape(3, 3)

            with redirect_stdout(StringIO()):
                raised = motion.raise_wrist(target, "test candidate")
            self.assertIsNotNone(raised)
            self.assertAlmostEqual(motion.table_clearance(raised) - original_clearance, .02, places=3)
            np.testing.assert_allclose(camera.xpos - original_position, [0, 0, .02], atol=.001)
            angle = Rotation.from_matrix(original_axes.T @ camera.xmat.reshape(3, 3)).magnitude()
            self.assertLess(angle, np.deg2rad(2))

    def test_wrist_housing_collision_skips_move(self):
        with Sim(replace(load(), items=[])) as station:
            motion = CalibrationMotion(station)
            start = station.joints()
            time = station.data.time
            target = np.array([-1.426, -1.636, 1.352, 1.013, 2.004, .5])
            log = StringIO()
            with redirect_stdout(log):
                self.assertFalse(motion.move(target, "test candidate"))
            self.assertIn("wrist_camera_housing / shoulder", log.getvalue())
            np.testing.assert_array_equal(station.joints(), start)
            self.assertEqual(station.data.time, time)

    def test_rendered_board(self):
        cfg = replace(load(), items=[], robot_xyz=[.008, -.01, 0], robot_rpy=[0, 0, 4])
        png = cv2.imencode(".png", BOARD.generateImage((1000, 700)))[1].tobytes()
        with Sim(cfg, board_png=png) as station:
            entries = collect(station, True)
            for name, cam in cfg.cameras.items():
                frame = station.capture(name)
                entry = entries[name]
                np.testing.assert_allclose(entry["intrinsics"], frame.intrinsics, atol=2)
                pose = np.asarray(entry["parent_from_camera"])
                if name != "wrist":
                    streams = entry["realsense"]
                    self.assertEqual(streams["color"], streams["depth"])
                    self.assertEqual(streams["depth"]["size"], [640, 480])
                    np.testing.assert_allclose(streams["depth"]["intrinsics"], frame.intrinsics)
                    np.testing.assert_array_equal(streams["color_from_depth"], np.eye(4))
                    r = Rotation.from_euler("xyz", cfg.robot_rpy, degrees=True).as_matrix()
                    pose[:3, 3] = r @ pose[:3, 3] + cfg.robot_xyz
                    pose[:3, :3] = r @ pose[:3, :3]
                else:
                    self.assertNotIn("realsense", entry)
                self.assertLess(np.linalg.norm(pose[:3, 3] - cam.xyz), .005)
                error = Rotation.from_matrix(pose[:3, :3].T @ cam.optical_axes())
                self.assertLess(error.magnitude(), np.deg2rad(1))

    def test_missing_inspection_board_uses_identity_extrinsics(self):
        cfg = load()
        png = cv2.imencode(".png", BOARD.generateImage((1000, 700)))[1].tobytes()
        log = StringIO()
        with Sim(replace(cfg, items=[]), board_png=png) as station:
            capture = station.capture

            def capture_with_hidden_board(name):
                frame = capture(name)
                if name == cfg.inspection_camera:
                    return replace(frame, rgb=np.zeros_like(frame.rgb))
                return frame

            with patch.object(station, "capture", side_effect=capture_with_hidden_board), redirect_stdout(log):
                entries = collect(station, True)

        self.assertEqual(set(entries), set(cfg.cameras))
        inspection = entries[cfg.inspection_camera]
        np.testing.assert_array_equal(inspection["parent_from_camera"], np.eye(4))
        self.assertEqual(inspection["intrinsics"], inspection["realsense"]["color"]["intrinsics"])
        self.assertIn("inspection is using identity extrinsics", log.getvalue())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            path.write_text(json.dumps(dict(version=1, cameras=entries), allow_nan=False))
            cfg = load_calibration(cfg, path)

        np.testing.assert_array_equal(cfg.cameras[cfg.inspection_camera].optical_axes(), np.eye(3))
