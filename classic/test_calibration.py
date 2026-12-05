"""Check the calibration file against the cameras that rendered the board."""

import unittest
from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibrate import BOARD, collect
from .config import load
from .sim import Sim


class CalibrationTest(unittest.TestCase):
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
