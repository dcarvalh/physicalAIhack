import unittest

import numpy as np
from asset_paths import ARM_USD, SCENE_ASSETS, STATION_ARM_USD
from layout import asset_info, layout
from pxr import Sdf, Usd, UsdShade

def test_arm_uses_only_built_in_material_assets():
    stage = Usd.Stage.Open(str(ARM_USD))
    assert stage.GetDefaultPrim().IsValid()
    materials = {
        attribute.Get().path
        for prim in stage.Traverse()
        for attribute in prim.GetAttributes()
        if attribute.GetTypeName() == Sdf.ValueTypeNames.Asset and attribute.Get()
    }
    assert materials == {"OmniPBR.mdl"}


def test_station_arm_colors_on_spawned_meshes():
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Robot").GetReferences().AddReference(str(STATION_ARM_USD))
    for mesh, value in (
        ("upper_arm/visuals/upper_arm_so101_v1/mesh", 0.9),
        ("gripper/visuals/camera_mount/mount/Cylinder_015", 0.015),
    ):
        prim = stage.GetPrimAtPath("/Robot/" + mesh)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader, _, _ = material.ComputeSurfaceSource("mdl")
        np.testing.assert_allclose(shader.GetInput("diffuse_color_constant").Get(), [value] * 3)


class LayoutTest(unittest.TestCase):
    def test_station_plates_keep_their_slots_and_bricks_fit_inside_tape(self):
        brick_colors = set()
        for seed in range(32):
            green = layout(seed, SCENE_ASSETS, plate_color="green")
            blue = layout(seed, SCENE_ASSETS, plate_color="blue")
            plates = {plate["color"]: plate for plate in green["plates"]}
            self.assertEqual(set(plates), {"green", "blue"})
            self.assertEqual(plates, {plate["color"]: plate for plate in blue["plates"]})
            self.assertGreater(plates["blue"]["xy"][0], plates["green"]["xy"][0])
            self.assertEqual(blue["plates"][0]["color"], "blue")
            reference = layout(0, SCENE_ASSETS, plate_color="green")
            for plate, initial in zip(green["plates"], reference["plates"]):
                self.assertLessEqual(np.linalg.norm(np.subtract(plate["xy"], initial["xy"])), 0.008)
            lower, upper = np.asarray(green["tape_bounds"])
            for brick in green["bricks"]:
                radius = np.linalg.norm(brick["size"][:2]) / 2
                self.assertTrue(np.all(lower <= np.array(brick["xy"]) - radius))
                self.assertTrue(np.all(np.array(brick["xy"]) + radius <= upper))
                brick_colors.update(brick["colors"])
        self.assertEqual(len(brick_colors), 13)
        self.assertTrue({"green", "blue"}.issubset(brick_colors))

    def test_seed_colors_scale_and_separation(self):
        for seed in range(10):
            a = layout(seed, SCENE_ASSETS, "2-2-2", "red", "green")
            self.assertEqual(a, layout(seed, SCENE_ASSETS, "2-2-2", "red", "green"))
            self.assertEqual(a["bricks"][0]["color"], "red")
            self.assertEqual(a["plates"][0]["color"], "green")
            np.testing.assert_allclose(
                a["bricks"][0]["size"], [0.0318, 0.0318, 0.02375], atol=1e-6
            )
            for brick in a["bricks"]:
                for plate in a["plates"]:
                    self.assertGreater(
                        np.linalg.norm(np.subtract(brick["xy"], plate["xy"])), 0.125
                    )
        self.assertNotEqual(layout(1, SCENE_ASSETS), layout(2, SCENE_ASSETS))
        self.assertEqual(asset_info(SCENE_ASSETS / "plate.usd")["unit"], 1.0)


def test_random_counts_shapes_colors_and_clear_drop_sites():
    counts = {name: set() for name in ("arena", "green", "blue")}
    shapes = set()
    for seed in range(160):
        scene = layout(seed, SCENE_ASSETS)
        arena = scene["bricks"]
        counts["arena"].add(len(arena))
        target = arena[0]
        shapes.update(b["shape"] for b in arena + scene["plate_bricks"])
        assert all(b["color"] != target["color"] for b in arena[1:] + scene["plate_bricks"])
        for plate in scene["plates"]:
            items = [b for b in scene["plate_bricks"] if b["plate_color"] == plate["color"]]
            counts[plate["color"]].add(len(items))
            for b in items:
                assert np.linalg.norm(np.subtract(b["xy"], plate["drop_xy"])) >= 0.058 - 1e-8
        for j, b in enumerate(arena):
            for other in arena[:j]:
                separation = np.linalg.norm(np.subtract(b["xy"], other["xy"]))
                assert separation > (np.linalg.norm(b["size"][:2]) + np.linalg.norm(other["size"][:2])) / 2
    assert counts == {"arena": set(range(1, 7)), "green": set(range(6)), "blue": set(range(6))}
    assert shapes == {"2-2-2"}
    for shape in ("4-2-1", "2-2-4"):
        scene = layout(0, SCENE_ASSETS, shape)
        assert {b["shape"] for b in scene["bricks"] + scene["plate_bricks"]} == {shape}


def test_spawn_rotations_cover_all_faces_and_clear_other_bricks():
    from scipy.spatial.transform import Rotation

    faces = set()
    for seed in range(32):
        scene = layout(seed, SCENE_ASSETS)
        boxes = []
        for obj in scene["bricks"] + scene["plate_bricks"]:
            q = obj["spawn_quat_wxyz"]
            np.testing.assert_allclose(np.linalg.norm(q), 1)
            axes = Rotation.from_quat(np.roll(q, -1)).as_matrix()
            axis = np.argmax(abs(axes[2]))
            faces.add((axis, np.sign(axes[2, axis])))
            half = abs(axes) @ np.asarray(obj["size"]) / 2
            center = np.array([*obj["xy"], obj["spawn_z"]])
            assert center[2] - half[2] > obj.get("support_z", 0)
            for other, extents in boxes:
                assert np.any(abs(center - other) > half + extents)
            boxes.append((center, half))
    assert len(faces) == 6
