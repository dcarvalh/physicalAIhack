"""Build the indoor lights and the window that casts sunlight on the table."""

from math import cos, radians, sin
from pathlib import Path

import numpy as np
import tomllib
from pxr import Gf, Sdf, UsdGeom, UsdLux

DEFAULT_CONFIG = Path(__file__).with_name("lighting.toml")


def _sample(rng, section, key):
    value = section[key]
    return float(rng.uniform(*value) if isinstance(value, list) else value)


def _temperature(light, kelvin):
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(kelvin)


def transform(prim, name):
    attribute = prim.GetPrim().GetAttribute("xformOp:" + name)
    if attribute:
        return attribute
    return getattr(prim, "Add" + name[0].upper() + name[1:] + "Op")()


class Lighting:
    """Use one sun and dome per batch. Give each station its own lamps and window."""

    def __init__(self, config_path, hdri_dir, batch_seed):
        self.config = tomllib.loads(DEFAULT_CONFIG.read_text())
        if config_path and Path(config_path).resolve() != DEFAULT_CONFIG.resolve():
            for section, values in tomllib.loads(Path(config_path).read_text()).items():
                unknown = values.keys() - self.config[section].keys()
                if unknown:
                    raise ValueError(
                        f"Unknown settings in [{section}]: {sorted(unknown)}"
                    )
                self.config[section].update(values)
        self.hdri_dir = Path(hdri_dir).resolve()
        self.batch_seed = int(batch_seed)
        rng = np.random.default_rng(batch_seed)
        dome = self.config["dome"]
        sun = self.config["sun"]
        self.dome = {
            "file": str(rng.choice(dome["files"])) if dome["files"] else None,
            "intensity": _sample(rng, dome, "intensity"),
            "yaw_deg": _sample(rng, dome, "yaw_deg"),
        }
        self.sun = {key: _sample(rng, sun, key) for key in sun}
        az, el = (radians(self.sun[key]) for key in ("azimuth_deg", "elevation_deg"))
        if (
            not -80 < self.sun["azimuth_deg"] < 80
            or not 1 < self.sun["elevation_deg"] < 85
        ):
            raise ValueError(
                "The sun must point down and through the window on the +Y side."
            )
        self.ray = np.array([sin(az) * cos(el), -cos(az) * cos(el), -sin(el)])
        self.sun["ray_direction"] = self.ray.tolist()

    def spawn_global(self, stage):
        dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Indoor")
        dome.CreateColorAttr(Gf.Vec3f(1.0))
        if self.dome["file"]:
            texture = (self.hdri_dir / self.dome["file"]).resolve()
            if not texture.is_relative_to(self.hdri_dir):
                raise ValueError(f"Select a panorama in {self.hdri_dir}: {self.dome['file']}")
            if not texture.is_file():
                raise FileNotFoundError(texture)
            dome.CreateTextureFormatAttr("latlong")
            dome.CreateTextureFileAttr(Sdf.AssetPath(str(texture)))
        else:
            dome.GetTextureFileAttr().Clear()
        dome.CreateIntensityAttr(self.dome["intensity"])
        transform(dome, "rotateZ").Set(self.dome["yaw_deg"])
        if not dome.GetPrim().HasAttribute("xformOp:rotateX:orientToStageUpAxis"):
            dome.OrientToStageUpAxis()
        sun = UsdLux.DistantLight.Define(stage, "/World/Lighting/Sun")
        sun.CreateAngleAttr(self.sun["diameter_deg"])
        sun.CreateIntensityAttr(self.sun["intensity"])
        _temperature(sun, self.sun["temperature_k"])
        UsdLux.ShadowAPI.Apply(sun.GetPrim()).CreateShadowEnableAttr(True)
        turn = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*self.ray))
        transform(sun, "orient").Set(Gf.Quatf(turn.GetQuat()))
        return {
            "batch_seed": self.batch_seed,
            "sun": self.sun.copy(),
            "dome": self.dome.copy(),
        }

    def spawn_station(self, stage, env_path, origin, seed):
        rng = np.random.default_rng([int(seed), 1])
        root = str(env_path) + "/Lighting"
        transform(UsdGeom.Xform.Define(stage, root), "translate").Set(Gf.Vec3d(*origin))
        cfg = self.config["lamps"]
        lamps = []
        for i, pos in enumerate(cfg["positions_m"]):
            center = np.array(pos) + rng.uniform(-cfg["jitter_m"], cfg["jitter_m"], 3)
            lamp = UsdLux.RectLight.Define(stage, f"{root}/Ceiling{i}")
            sample = {
                key: _sample(rng, cfg, key)
                for key in (
                    "width_m",
                    "height_m",
                    "intensity",
                    "temperature_k",
                    "yaw_deg",
                )
            }
            sample["center_m"] = center.tolist()
            transform(lamp, "translate").Set(Gf.Vec3d(*center))
            transform(lamp, "rotateZ").Set(sample["yaw_deg"])
            lamp.CreateWidthAttr(sample["width_m"])
            lamp.CreateHeightAttr(sample["height_m"])
            lamp.CreateIntensityAttr(sample["intensity"])
            _temperature(lamp, sample["temperature_k"])
            lamps.append(sample)

        cfg = self.config["window"]
        patch = np.array(
            [_sample(rng, cfg, "patch_x_m"), _sample(rng, cfg, "patch_y_m"), 0]
        )
        center = patch + self.ray * ((cfg["wall_y_m"] - patch[1]) / self.ray[1])
        w, h, bar = (_sample(rng, cfg, key) for key in ("width_m", "height_m", "bar_m"))
        if not 0 < bar < min(w, h):
            raise ValueError("Window bars must fit inside the opening.")
        # Six opaque boxes leave four open panes. The wall is beside the table.
        outer_w, outer_h, depth = max(1.65, w + 0.4), max(1.45, h + 0.4), 0.016
        pieces = [
            ("Left", -(outer_w + w) / 4, 0, (outer_w - w) / 2, outer_h),
            ("Right", (outer_w + w) / 4, 0, (outer_w - w) / 2, outer_h),
            ("Sill", 0, -(outer_h + h) / 4, w, (outer_h - h) / 2),
            ("Lintel", 0, (outer_h + h) / 4, w, (outer_h - h) / 2),
            ("Vertical", 0, 0, bar, h),
            ("Horizontal", 0, 0, w, bar),
        ]
        for name, dx, dz, width, height in pieces:
            cube = UsdGeom.Cube.Define(stage, f"{root}/Window/{name}")
            cube.CreateSizeAttr(1.0)
            transform(cube, "translate").Set(Gf.Vec3d(*(center + [dx, 0, dz])))
            transform(cube, "scale").Set(Gf.Vec3f(width, depth, height))
            cube.CreateDisplayColorAttr([(0.38, 0.40, 0.42)])
        window = {
            "center_m": center.tolist(),
            "patch_m": patch.tolist(),
            "opening_m": [w, h],
            "bar_m": bar,
            "wall_size_m": [outer_w, depth, outer_h],
        }
        return {
            "seed": int(seed),
            "origin_m": list(map(float, origin)),
            "lamps": lamps,
            "window": window,
        }
