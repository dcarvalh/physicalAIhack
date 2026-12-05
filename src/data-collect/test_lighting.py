"""Check the authored lights and the sunlight paths in metres."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from asset_paths import HDRI_DIR
from lighting import DEFAULT_CONFIG
from pxr import Gf, Usd, UsdGeom, UsdLux


def test_all_default_panoramas_are_present():
    config = tomllib.loads(DEFAULT_CONFIG.read_text())
    for filename in config["dome"]["files"]:
        assert (HDRI_DIR / filename).is_file()


def test_panorama_must_be_inside_the_asset_directory(tmp_path):
    texture = tmp_path / "external.exr"
    texture.touch()
    cfg = tmp_path / "light.toml"
    cfg.write_text(f'[dome]\nfiles = [{json.dumps(str(texture))}]\n')
    with pytest.raises(ValueError, match="Select a panorama"):
        make_stage(config=cfg)


def make_stage(seed=12, config=None, origin=(0, 0, 0)):
    from lighting import Lighting

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    lights = Lighting(config, HDRI_DIR, seed)
    world = lights.spawn_global(stage)
    env = lights.spawn_station(stage, "/World/Env", origin, seed)
    json.dumps([world, env], allow_nan=False)
    return stage, world, env


def test_reproducible_indoor_dome_and_overhead_lights():
    stage, world, env = make_stage()
    assert (world, env) == make_stage()[1:]
    _, other_world, other_env = make_stage(29)
    assert world != other_world and env != other_env
    (dome,) = [UsdLux.DomeLight(p) for p in stage.Traverse() if p.IsA(UsdLux.DomeLight)]
    assert Path(dome.GetTextureFileAttr().Get().path).resolve().parent == HDRI_DIR
    assert Path(dome.GetTextureFileAttr().Get().path).is_file()
    assert dome.GetTextureFormatAttr().Get() == "latlong"
    lamps = [UsdLux.RectLight(p) for p in stage.Traverse() if p.IsA(UsdLux.RectLight)]
    assert len(lamps) == 2
    for lamp in lamps:
        transform = lamp.ComputeLocalToWorldTransform(0)
        assert transform.ExtractTranslation()[2] > 0.6
        assert transform.TransformDir(Gf.Vec3d(0, 0, -1))[2] < -0.99
        assert lamp.GetWidthAttr().Get() > 0 and lamp.GetHeightAttr().Get() > 0


def test_physical_window_casts_frame_and_mullion_shadows():
    stage, _, env = make_stage(origin=(0, 3, 0))
    (sun,) = [
        UsdLux.DistantLight(p) for p in stage.Traverse() if p.IsA(UsdLux.DistantLight)
    ]
    ray = np.array(sun.ComputeLocalToWorldTransform(0).TransformDir(Gf.Vec3d(0, 0, -1)))
    assert ray[1] < 0 and ray[2] < 0
    window = env["window"]
    # Project test points onto the frame along the actual light direction.
    x, y, z = np.array(window["center_m"]) + [0, 3, 0]
    width, height = window["opening_m"]
    panes = [
        (x + dx, y, z + dz)
        for dx, dz in [
            (width / 4, height / 4),
            (0, height / 4),
            (width / 4, 0),
            (0.65 * width, height / 4),
        ]
    ]
    boxes = []
    cache = UsdGeom.BBoxCache(0, ["default"])
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Cube):
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            boxes.append((np.array(bounds.GetMin()), np.array(bounds.GetMax())))
    for point, expect_shadow in zip(panes, [False, True, True, True]):
        table = point - ray * (point[2] / ray[2])
        assert abs(table[0] - 0.22) < 0.35 and abs(table[1] - 3) < 0.35
        assert (
            any(np.all(a <= point) and np.all(point <= b) for a, b in boxes)
            == expect_shadow
        )


def test_zero_sun_and_fixed_hdri(tmp_path):
    cfg = tmp_path / "light.toml"
    cfg.write_text(
        '[sun]\nintensity = 0\n[dome]\nfiles = ["university_workshop_1k.exr"]\n'
    )
    stage, world, _ = make_stage(config=cfg)
    assert world["sun"]["intensity"] == 0
    assert world["dome"]["file"] == "university_workshop_1k.exr"
    assert all(
        UsdLux.DistantLight(p).GetIntensityAttr().Get() == 0
        for p in stage.Traverse()
        if p.IsA(UsdLux.DistantLight)
    )


def test_reset_updates_existing_lights():
    from lighting import Lighting

    stage, first_sky, first_station = make_stage()
    paths = [prim.GetPath() for prim in stage.Traverse()]
    lights = Lighting(DEFAULT_CONFIG, HDRI_DIR, 29)
    sky = lights.spawn_global(stage)
    station = lights.spawn_station(stage, "/World/Env", np.zeros(3), 29)
    assert paths == [prim.GetPath() for prim in stage.Traverse()]
    assert (sky, station) != (first_sky, first_station)
    _, expected_sky, expected_station = make_stage(29)
    assert (sky, station) == (expected_sky, expected_station)
