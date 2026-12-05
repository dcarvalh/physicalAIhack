"""Read the USD units and color variants. Sample one station in metres."""

from functools import cache

import numpy as np
from pxr import Usd, UsdGeom


@cache
def asset_info(path):
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    bounds = (
        UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
        .ComputeWorldBound(root)
        .ComputeAlignedRange()
    )
    return {
        "file": path.name,
        "unit": unit,
        "size": (np.array(bounds.GetSize()) * unit).tolist(),
        "center": (np.array(bounds.GetMidpoint()) * unit).tolist(),
        "colors": root.GetVariantSet("color").GetVariantNames(),
    }


def layout(seed, assets, shape="2-2-2", brick_color=None, plate_color=None):
    rng = np.random.default_rng(seed)
    brick = asset_info(assets / f"duplo-brick-{shape}.usd")
    plate = asset_info(assets / "plate.usd")

    def pair(info, selected, x, y, yaw):
        colors = info["colors"]
        if selected is not None and selected not in colors:
            raise ValueError(f"{info['file']} has these colors: {colors}")
        target = selected or str(rng.choice(colors))
        other = str(rng.choice([c for c in colors if c != target]))
        sign = rng.choice([-1, 1])
        objects = []
        for color in (target, other):
            xy = [
                float(x + rng.uniform(-0.005, 0.005)),
                float(sign * y + rng.uniform(-0.004, 0.004)),
            ]
            objects.append(
                dict(
                    **info,
                    color=color,
                    xy=xy,
                    yaw=float(yaw + rng.uniform(-0.055, 0.055)),
                )
            )
            sign = -sign
        return objects

    return {
        "seed": seed,
        "bricks": pair(brick, brick_color, 0.232, 0.049, np.pi / 2),
        "plates": pair(plate, plate_color, 0.195, 0.181, 0),
        "wrist_xyz": (
            np.array([-0.005, 0.060, -0.062]) + rng.uniform(-0.002, 0.002, 3)
        ).tolist(),
        "wrist_rpy_deg": rng.uniform(-2, 2, 3).tolist(),
    }
