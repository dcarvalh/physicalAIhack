"""Run from the workspace root with python -m unittest classic.test_sort."""

import unittest
from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import load
from .perception import estimate
from .sim import Sim
from .task import sort


class StationTest(unittest.TestCase):
    def test_duplo_mesh(self) -> None:
        cfg = load()
        with Sim(cfg) as station:
            for name in cfg.order:
                geom = station.model.geom(name)
                self.assertEqual(geom.type.item(), mujoco.mjtGeom.mjGEOM_MESH)
                mesh = station.model.mesh("duplo_2x2x2")
                self.assertEqual(geom.dataid.item(), mesh.id)
                first = mesh.vertadr.item()
                points = station.model.mesh_vert[first : first + mesh.vertnum.item()]
                vertices = points @ station.data.geom(name).xmat.reshape(3, 3).T
                vertices += station.data.geom(name).xpos
                body = station.data.body(name)
                local = (vertices - body.xpos) @ body.xmat.reshape(3, 3)
                half = np.array([0.0318, 0.0318, 0.02375]) / 2
                np.testing.assert_allclose(local.min(axis=0), -half, atol=1e-6)
                np.testing.assert_allclose(local.max(axis=0), half, atol=1e-6)

    def test_camera_poses(self) -> None:
        cfg = load()
        with Sim(cfg) as station:
            frames = [station.capture(name) for name in cfg.views]
            self.assertIsNone(station.capture("wrist").depth)
            for item in cfg.items:
                for method in ("plane", "box"):
                    pose = estimate(method, item, frames)
                    np.testing.assert_allclose(pose.center, item.xyz, atol=0.004)
                    expected = Rotation.from_euler("xyz", item.rpy, degrees=True).as_matrix()
                    equivalent = (
                        expected[:, :2] if item.size[0] == item.size[1] else expected[:, :1]
                    )
                    self.assertGreater(np.max(np.abs(pose.axes[:, 0] @ equivalent)), 0.98)
                    self.assertGreater(pose.axes[:, 2] @ expected[:, 2], 0.99)

    def test_sort(self) -> None:
        cfg = load()
        for routes in (cfg.routes, {"good": "red", "bad": "green"}):
            with Sim(cfg) as station:
                records = sort(replace(cfg, routes=routes), station)
                self.assertEqual([r.plate for r in records], list(routes.values()))
                for r in records:
                    self.assertTrue(station.on_plate(r.brick, r.plate))
                    self.assertGreater(r.inspection_pixels, 20)

    def test_tilted_plate(self) -> None:
        cfg = load()
        tilted = replace(cfg.items[-1], xyz=[0.19, -0.15, 0.02], rpy=[9, -6, 32])
        cfg = replace(cfg, items=[*cfg.items[:-1], tilted])
        with Sim(cfg) as station:
            frames = [station.capture(name) for name in cfg.views]
            expected = Rotation.from_euler("xyz", tilted.rpy, degrees=True).as_matrix()
            for method in ("plane", "box"):
                pose = estimate(method, tilted, frames)
                np.testing.assert_allclose(pose.center, tilted.xyz, atol=0.004)
                self.assertGreater(pose.axes[:, 2] @ expected[:, 2], 0.997)
                self.assertGreater(abs(pose.axes[:, 0] @ expected[:, 0]), 0.99)

    def test_move_station_in_world(self) -> None:
        cfg = load()
        rotation = Rotation.from_euler("z", 17, degrees=True)
        offset = np.array([0.012, -0.018, 0])

        def point(xyz: list[float]) -> list[float]:
            return (rotation.apply(xyz) + offset).tolist()

        items = [replace(o, xyz=point(o.xyz), rpy=[0, 0, o.rpy[2] + 17]) for o in cfg.items]
        cams = {
            name: cam
            if name == "wrist"
            else replace(
                cam,
                xyz=point(cam.xyz),
                target=point(cam.target),
                up=rotation.apply(cam.up).tolist(),
                stand_xy=point([*cam.stand_xy, 0])[:2],
            )
            for name, cam in cfg.cameras.items()
        }
        cfg = replace(
            cfg,
            items=items,
            cameras=cams,
            robot_xyz=offset.tolist(),
            robot_rpy=[0, 0, 17],
            inspection_xyz=point(cfg.inspection_xyz),
        )
        with Sim(cfg) as station:
            results = sort(cfg, station)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(station.on_plate(r.brick, r.plate) for r in results))
