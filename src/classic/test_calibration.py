"""Check the calibration file against the cameras that rendered the board."""

import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibrate import BOARD, collect
from .calibration_motion import CalibrationMotion
from .config import load
from .sim import Sim


class CalibrationTest(unittest.TestCase):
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
                    r = Rotation.from_euler("xyz", cfg.robot_rpy, degrees=True).as_matrix()
                    pose[:3, 3] = r @ pose[:3, 3] + cfg.robot_xyz
                    pose[:3, :3] = r @ pose[:3, :3]
                self.assertLess(np.linalg.norm(pose[:3, 3] - cam.xyz), .005)
                error = Rotation.from_matrix(pose[:3, :3].T @ cam.optical_axes())
                self.assertLess(error.magnitude(), np.deg2rad(1))
