"""Keep one set of PhysX bodies for all episodes at a station."""

from functools import cache

import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from asset_paths import SCENE_ASSETS
from layout import PALETTE, SHAPES, asset_info
from station_geometry import object_prim


MAX_BRICKS = 16  # Six bricks in the arena and five on each plate.


def parked(slot, shape):
    # Keep unused bodies outside the camera range and clear of all other bodies.
    return [3.0 + slot * 0.2, SHAPES.index(shape) * 0.2, -2.0]


def spawn_pool(stage, path, origin, plates, material, label):
    # Each logical slot has one body per shape and one permanent mask ID.
    for slot in range(MAX_BRICKS):
        for shape in SHAPES:
            x, y, z = parked(slot, shape)
            item = dict(
                asset_info(SCENE_ASSETS / f"duplo-brick-{shape}.usd"),
                color="red", xy=[x, y], spawn_z=z, spawn_quat_wxyz=[1, 0, 0, 0],
            )
            prim = f"{path}/Brick{slot}_{shape.replace('-', '')}"
            object_prim(stage, prim, item, origin, True, material)
            label(stage.GetPrimAtPath(prim), labels=[f"bricks{slot}"])
    for j, plate in enumerate(plates):
        prim = f"{path}/Plate{j}"
        object_prim(stage, prim, plate, origin, False, material)
        body = stage.GetPrimAtPath(prim)
        UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
        label(body, labels=[f"plates{j}"])


@cache
def plastic_color(filename, color):
    if color in PALETTE:
        return Gf.Vec3f(*PALETTE[color])
    stage = Usd.Stage.CreateInMemory()
    model = stage.DefinePrim("/Model")
    model.GetReferences().AddReference(str(SCENE_ASSETS / filename))
    model.GetVariantSet("color").SetVariantSelection(color)
    return UsdShade.Shader.Get(stage, "/Model/Plastic/Surface").GetInput("diffuseColor").Get()


class ObjectPool:
    def __init__(self, view, stage, origins):
        self.stage, self.origins = stage, origins
        self.bricks = view.create_rigid_body_view("/World/env_*/Brick*")
        self.plates = view.create_rigid_body_view("/World/env_*/Plate*")
        self.rows = {path: i for i, path in enumerate(self.bricks.prim_paths)}
        self.plate_rows = {path: i for i, path in enumerate(self.plates.prim_paths)}
        self.colors = {}

    def color(self, path, item):
        color = item["color"]
        if self.colors.get(path) == color:
            return
        rgb = plastic_color(item["file"], color)
        shader = UsdShade.Shader.Get(self.stage, path + "/Model/Plastic/Surface")
        shader.GetInput("diffuseColor").Set(rgb)
        UsdGeom.Mesh.Get(self.stage, path + "/Model/Mesh").GetDisplayColorAttr().Set([rgb])
        self.colors[path] = color

    def reset(self, layouts):
        poses = self.bricks.get_transforms().clone()
        plates = self.plates.get_transforms().clone()
        gravity = self.bricks.get_disable_gravities().clone()
        gravity.fill_(1)
        self.active = []
        # Set the full pose arrays on the host before one transfer to the GPU.
        bricks_np = poses.cpu().numpy().copy()
        plates_np = plates.cpu().numpy().copy()
        for i, (origin, info) in enumerate(zip(self.origins, layouts, strict=True)):
            env = f"/World/env_{i:06d}"
            items = info["bricks"] + info["plate_bricks"]
            active = []
            for slot in range(MAX_BRICKS):
                for shape in SHAPES:
                    path = f"{env}/Brick{slot}_{shape.replace('-', '')}"
                    row = self.rows[path]
                    if slot < len(items) and items[slot]["shape"] == shape:
                        item = items[slot]
                        xyz = [*item["xy"], item["spawn_z"]]
                        quat = np.roll(item["spawn_quat_wxyz"], -1)
                        self.color(path, item)
                        gravity[row] = 0
                        active.append(row)
                    else:
                        xyz, quat = parked(slot, shape), [0, 0, 0, 1]
                    bricks_np[row] = [*(origin + xyz), *quat]
            self.active.append(active)
            for j, item in enumerate(info["plates"]):
                path = f"{env}/Plate{j}"
                self.color(path, item)
                half = item["yaw"] / 2
                plates_np[self.plate_rows[path]] = [
                    *(origin + [*item["xy"], 0]), 0, 0, np.sin(half), np.cos(half)
                ]
        rows = torch.arange(len(poses), dtype=torch.int32, device=poses.device)
        self.bricks.set_disable_gravities(gravity, rows.to(gravity.device))
        self.bricks.set_transforms(torch.as_tensor(bricks_np, device=poses.device), rows)
        self.bricks.set_velocities(torch.zeros_like(self.bricks.get_velocities()), rows)
        rows = torch.arange(len(plates), dtype=torch.int32, device=plates.device)
        targets = torch.as_tensor(plates_np, device=plates.device)
        self.plates.set_transforms(targets, rows)

    def poses(self, i):
        values = self.bricks.get_transforms()[self.active[i]].cpu().numpy()
        values[:, :3] -= self.origins[i]
        return values[:, [0, 1, 2, 6, 3, 4, 5]]

    def velocities(self, i):
        return self.bricks.get_velocities()[self.active[i]]
