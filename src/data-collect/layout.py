"""Read the USD units and color variants. Sample one station in metres."""

from functools import cache

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

BRICK_SHAPES = ("2-2-2", "4-2-1", "2-2-4")
MAX_BRICKS = 16  # Six arena bricks and five bricks on each plate.


TAPE_BOUNDS = ((0.148, -0.090), (0.355, 0.165))
PLATE_SLOTS = {"green": (0.070, -0.189), "blue": (0.280, -0.178)}


# Linear RGB for the plastic surface. Keep neutral colors for explicit requests.
PALETTE = {
    "red": (0.72, 0.012, 0.016), "orange": (0.95, 0.14, 0.008),
    "yellow": (0.90, 0.62, 0.005), "green": (0.009, 0.38, 0.035),
    "lime": (0.24, 0.64, 0.008), "blue": (0.008, 0.065, 0.68),
    "purple": (0.30, 0.012, 0.54), "pink": (0.86, 0.012, 0.24),
}


def pool_shapes(shape):
    if shape == "mixed":
        groups = (MAX_BRICKS + len(BRICK_SHAPES) - 1) // len(BRICK_SHAPES)
        return BRICK_SHAPES * groups
    return (shape,) * MAX_BRICKS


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
    shapes = pool_shapes(shape)
    slots = np.arange(len(shapes))
    if shape == "mixed":
        shape_rng = np.random.default_rng([seed, 4])
        # Each group has one body of each shape. Shuffle each group separately.
        for group in slots.reshape(-1, len(BRICK_SHAPES)):
            shape_rng.shuffle(group)
    slot_order = iter(slots)

    def brick_item(color, xy):
        slot = int(next(slot_order))
        brick_shape = shapes[slot]
        asset = asset_info(assets / f"duplo-brick-{brick_shape}.usd")
        if color not in asset["colors"]:
            raise ValueError(f"Select a brick color from {asset['colors']}.")
        return dict(**asset, shape=brick_shape, pool_slot=slot, color=color, xy=list(xy))

    plate = asset_info(assets / "plate.usd")
    if plate_color == "light_blue":
        plate_color = "blue"
    if plate_color is not None and plate_color not in PLATE_SLOTS:
        raise ValueError("Select the green or blue plate.")

    target = brick_color or str(rng.choice(list(PALETTE)))
    other_colors = [name for name in PALETTE if name != target]
    # The near column is in reach. Each cell fits the longest brick at any yaw.
    cells = [(x, y) for x in (0.190, 0.272) for y in (-0.038, 0.044, 0.123)]
    first = int(rng.integers(2))
    order = [first, *rng.permutation([i for i in range(6) if i != first])]
    bricks = []
    for index in order[:rng.integers(1, 7)]:
        xy = np.array(cells[index]) + rng.uniform(-0.002, 0.002, 2)
        color = str(rng.choice(other_colors)) if bricks else target
        bricks.append(brick_item(color, xy))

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
    plate_bricks = []
    for plate_index, item in enumerate(plates):
        yaw = item["yaw"]
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        center = np.array(item["xy"])
        drop = np.array([-0.050, 0.030] if item["color"] == "blue" else [0, 0.060])
        item["drop_xy"] = (center + rotation @ drop).tolist()
        # Place bricks in the flat center of the round dish, away from its raised rim.
        count = int(plate_rng.integers(0, 6))
        if shape == "mixed" and plate_index == 1 and len(bricks) + len(plate_bricks) == 1:
            count = max(1, count)
        forward = drop / np.linalg.norm(drop)
        across = np.array([-forward[1], forward[0]])
        slots = [(-0.040, -0.020), (-0.040, 0.020), (0, -0.040), (0, 0), (0, 0.040)]
        for slot in plate_rng.permutation(len(slots))[:count]:
            x, y = slots[slot] if count > 1 else (-0.028, 0)
            xy = center + rotation @ (forward * x + across * y)
            obj = brick_item(str(rng.choice(other_colors)), xy)
            obj.update(plate_color=item["color"], support_z=0.010)
            plate_bricks.append(obj)
    orientation_rng = np.random.default_rng([seed, 3])
    boxes = []
    placed_on_plates = []
    for brick in bricks + plate_bricks:
        rotation = Rotation.random(random_state=orientation_rng)
        half = np.abs(rotation.as_matrix()) @ np.asarray(brick["size"]) / 2
        xy = np.asarray(brick["xy"])
        bottom = brick.get("support_z", 0) + 0.005
        if shape == "mixed" and "plate_color" in brick:
            # Leave out a plate brick if its starting pose touches another brick.
            if any(
                np.all(np.abs(xy - other_xy) < half[:2] + extent[:2] + 0.003)
                for other_xy, extent, _ in boxes
            ):
                continue
            placed_on_plates.append(brick)
        for other_xy, other_half, top in boxes:
            if np.all(np.abs(xy - other_xy) < half[:2] + other_half[:2] + 0.002):
                bottom = max(bottom, top + 0.003)
        brick["spawn_z"] = float(bottom + half[2])
        brick["spawn_quat_wxyz"] = rotation.as_quat()[[3, 0, 1, 2]].tolist()
        boxes.append((xy, half, bottom + 2 * half[2]))
    if shape == "mixed":
        plate_bricks = placed_on_plates
    target_plate = plate_color or str(plate_rng.choice(list(PLATE_SLOTS)))
    plates.sort(key=lambda item: item["color"] != target_plate)

    return {
        "seed": seed,
        "bricks": bricks,
        "plates": plates,
        "plate_bricks": plate_bricks,
        "tape_bounds": [list(point) for point in TAPE_BOUNDS],
        "wrist_xyz": (
            np.array([-0.005, 0.060, -0.062]) + rng.uniform(-0.002, 0.002, 3)
        ).tolist(),
        "wrist_rpy_deg": rng.uniform(-2, 2, 3).tolist(),
    }
