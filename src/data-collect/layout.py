"""Read the USD units and color variants. Sample one station in metres."""

from functools import cache

import numpy as np
from pxr import Usd, UsdGeom

TAPE_BOUNDS = ((0.148, -0.090), (0.355, 0.165))
PLATE_SLOTS = {"green": (0.070, -0.189), "blue": (0.280, -0.178)}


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

    if brick_color is not None and brick_color not in brick["colors"]:
        raise ValueError(f"Select a brick color from {brick['colors']}.")
    if plate_color == "light_blue":
        plate_color = "blue"
    if plate_color is not None and plate_color not in PLATE_SLOTS:
        raise ValueError("Select the green or blue plate.")

    target_brick = brick_color or str(rng.choice(brick["colors"]))
    other_brick = str(rng.choice([c for c in brick["colors"] if c != target_brick]))
    side = rng.choice([-1, 1])
    bricks = [
        dict(
            **brick,
            color=color,
            xy=[
                float(rng.uniform(0.180, 0.222 if sign < 0 else 0.245)),
                float(sign * rng.uniform(0.043, 0.064 if sign < 0 else 0.085)),
            ],
            yaw=float(np.pi / 2 + rng.uniform(-0.12, 0.12)),
        )
        for color, sign in ((target_brick, side), (other_brick, -side))
    ]

    # Use a separate random stream so the requested colors cannot move a plate.
    plate_rng = np.random.default_rng([seed, 2])
    plates = []
    for color, center in PLATE_SLOTS.items():
        angle = plate_rng.uniform(0, 2 * np.pi)
        distance = 0.004 * np.sqrt(plate_rng.uniform())
        jitter = distance * np.array([np.cos(angle), np.sin(angle)])
        plates.append(
            dict(
                **plate,
                color=color,
                xy=(center + jitter).tolist(),
                yaw=float(plate_rng.uniform(-0.035, 0.035)),
            )
        )
    target_plate = plate_color or str(plate_rng.choice(list(PLATE_SLOTS)))
    plates.sort(key=lambda item: item["color"] != target_plate)

    return {
        "seed": seed,
        "bricks": bricks,
        "plates": plates,
        "tape_bounds": [list(point) for point in TAPE_BOUNDS],
        "wrist_xyz": (
            np.array([-0.005, 0.060, -0.062]) + rng.uniform(-0.002, 0.002, 3)
        ).tolist(),
        "wrist_rpy_deg": rng.uniform(-2, 2, 3).tolist(),
    }
