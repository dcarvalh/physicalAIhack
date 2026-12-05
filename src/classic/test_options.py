"""Check station changes and extension points."""

import unittest
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from .calibration import load_calibration
from .config import Item, load
from .hardware import MotorMap
from .perception import Frame, Pose, estimate
from .sim import Sim
from .task import sort


def custom_pose(item: Item, frames: list[Frame]) -> Pose:
    return Pose(np.zeros(3), np.eye(3))


class OptionsTest(unittest.TestCase):
    def test_external_estimator(self) -> None:
        pose = estimate("classic.test_options:custom_pose", load().items[0], [])
        np.testing.assert_array_equal(pose.axes, np.eye(3))

    def test_motor_units(self) -> None:
        units = MotorMap([1, -1, 1, 1, 1], [1, 0, 0, 0, 0], [-0.10, 1.0])
        q = np.array([0, 0.1, -0.4, 0.3, -0.2, 0.45])
        action = units.to_driver(q)
        self.assertAlmostEqual(action["gripper.pos"], 50)
        self.assertAlmostEqual(action["shoulder_pan.pos"], 1)
        self.assertAlmostEqual(action["shoulder_lift.pos"], -np.rad2deg(0.1))
        np.testing.assert_allclose(units.from_driver(action), q)

    def test_two_bricks_on_one_plate(self) -> None:
        cfg = replace(load(), mock={"blue": "good", "purple": "good"})
        with Sim(cfg) as station:
            results = sort(cfg, station)
            self.assertTrue(all(station.on_plate(r.brick, "green") for r in results))

    def test_invisible_brick(self) -> None:
        cfg = load()
        with Sim(cfg) as station:
            frame = station.capture("overview")
            frame.rgb.fill(0)
            with self.assertRaisesRegex(ValueError, "Too few depth pixels"):
                estimate("plane", cfg.items[0], [frame])

    def test_fixed_camera_mount(self) -> None:
        cfg = load()
        with Sim(cfg) as station:
            for name in cfg.cameras.keys() - {"wrist"}:
                housing = station.model.geom(f"{name}_housing")
                post = station.model.geom(f"{name}_post")
                self.assertEqual((post.contype.item(), post.conaffinity.item()), (0, 0))
                self.assertEqual(mujoco.MjvOption().geomgroup[post.group.item()], 0)
                np.testing.assert_allclose(post.pos[:2], housing.pos[:2])
                axis = station.data.geom_xmat[post.id].reshape(3, 3)[:, 2]
                np.testing.assert_allclose(np.abs(axis), [0, 0, 1], atol=1e-12)
                self.assertAlmostEqual(post.pos[2] + post.size[1], housing.pos[2])
                self.assertLess(post.pos[2] - post.size[1], 0)
                for part in ("mast", "boom", "leg0", "leg1", "leg2"):
                    with self.assertRaises(KeyError):
                        station.model.geom(f"{name}_{part}")

    def test_sort_with_real_station_calibration(self) -> None:
        station_files = Path(__file__).resolve().parents[2] / "calibrations" / "station"
        cfg = load_calibration(
            load(station_files / "local-station.toml"),
            station_files / "local-cameras.json",
        )
        with Sim(cfg) as station:
            results = sort(cfg, station)
        self.assertEqual([(r.brick, r.plate) for r in results], [("blue", "green"), ("purple", "red")])

    def test_waypoint_and_inspector(self) -> None:
        cfg = load()
        cfg = replace(
            cfg,
            order=["blue"],
            items=[x for x in cfg.items if x.name != "purple"],
            waypoints={"checkpoint": [0.23, 0, 0.076]},
            sequence=["pick", "checkpoint", "inspect", "place"],
            inspector="classic.test_options:inspect_bad",
        )
        with Sim(cfg) as station:
            records = sort(cfg, station)
            self.assertEqual(records[0].plate, "red")


def inspect_bad(brick: Item, depth_view: Frame, wrist_view: Frame) -> str:
    assert brick.name == "blue" and depth_view.depth is not None and wrist_view.depth is None
    return "bad"
