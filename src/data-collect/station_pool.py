"""Keep one set of PhysX bodies for all episodes at a station."""

from functools import cache

import numpy as np
import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from asset_paths import SCENE_ASSETS
from layout import PALETTE, asset_info, pool_shapes
from station_geometry import object_prim


def parked(slot):
    # Keep unused bodies outside the camera range and clear of all other bodies.
    return [3.0 + slot * 0.2, 0.0, -2.0]


def add_smudge(stage, path, seed):
    # Change the roughness on a small part of one face. The mark moves with the mesh.
    mesh = UsdGeom.Mesh.Get(stage, path + "/Model/Mesh")
    points = np.asarray(mesh.GetPointsAttr().Get())
    low, high = points.min(axis=0), points.max(axis=0)
    rng = np.random.default_rng(seed)
    center = low + rng.uniform(0.30, 0.70, 3) * (high - low)
    face = int(rng.integers(3))
    center[face] = high[face]
    radius = (high - low) * [0.23, 0.20, 0.24]
    distance = np.sum(((points - center) / radius) ** 2, axis=1)
    roughness = (0.25 + 0.16 * np.exp(-0.5 * distance)).astype(np.float32)
    values = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "smudgeRoughness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    )
    values.Set(Vt.FloatArray.FromNumpy(roughness))
    reader = UsdShade.Shader.Define(stage, path + "/Model/Plastic/Smudge")
    reader.CreateIdAttr("UsdPrimvarReader_float")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("smudgeRoughness")
    surface = UsdShade.Shader.Get(stage, path + "/Model/Plastic/Surface")
    surface.GetInput("roughness").ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float)
    )


def spawn_pool(stage, path, origin, plates, material, shape, *, smudges=False):
    for slot, brick_shape in enumerate(pool_shapes(shape)):
        x, y, z = parked(slot)
        item = dict(
            asset_info(SCENE_ASSETS / f"duplo-brick-{brick_shape}.usd"),
            color="red", xy=[x, y], spawn_z=z, spawn_quat_wxyz=[1, 0, 0, 0],
        )
        prim = f"{path}/Brick{slot}"
        object_prim(stage, prim, item, origin, True, material)
        if smudges:
            add_smudge(stage, prim, slot)
    for j, plate in enumerate(plates):
        prim = f"{path}/Plate{j}"
        object_prim(stage, prim, plate, origin, False, material)
        body = stage.GetPrimAtPath(prim)
        UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)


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
        self.slots_per_station = len(self.rows) // len(origins)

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
            for slot in range(self.slots_per_station):
                path = f"{env}/Brick{slot}"
                row = self.rows[path]
                bricks_np[row] = [*(origin + parked(slot)), 0, 0, 0, 1]
            for item in items:
                path = f"{env}/Brick{item['pool_slot']}"
                row = self.rows[path]
                xyz = [*item["xy"], item["spawn_z"]]
                quat = np.roll(item["spawn_quat_wxyz"], -1)
                self.color(path, item)
                gravity[row] = 0
                active.append(row)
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
