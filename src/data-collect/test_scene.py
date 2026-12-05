import unittest

import numpy as np
from asset_paths import ARM_USD, SCENE_ASSETS
from layout import asset_info, layout
from pxr import Sdf, Usd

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


class LayoutTest(unittest.TestCase):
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
