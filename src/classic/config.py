"""Read the station description. Use metres and XYZ Euler angles in degrees."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tomllib


@dataclass(frozen=True)
class Item:
    name: str
    kind: str
    rgb: list[float]
    size: list[float]
    xyz: list[float]
    rpy: list[float]
    shape: str = "box"
    # Colour matching: hue tolerance in degrees and the least saturation a pixel needs.
    hue_tol_deg: float = 12.0
    min_saturation: float = 0.35

    @property
    def stud_height(self) -> float:
        return 0.0046 if self.shape == "duplo_2x2x2" else 0.0


@dataclass(frozen=True)
class Camera:
    xyz: list[float]
    target: list[float]
    up: list[float]
    fovy: float = 45.0
    stand_xy: list[float] | None = None

    def optical_axes(self) -> np.ndarray:
        forward = np.subtract(self.target, self.xyz, dtype=float)
        if not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-8:
            raise ValueError("The camera needs a finite center ray.")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        if not np.isfinite(right).all() or np.linalg.norm(right) < 1e-8:
            raise ValueError("The camera up direction must differ from its center ray.")
        right /= np.linalg.norm(right)
        return np.column_stack((right, np.cross(forward, right), forward))


@dataclass(frozen=True)
class Config:
    backend: str
    estimator: str
    robot_xyz: list[float]
    robot_rpy: list[float]
    cameras: dict[str, Camera]
    items: list[Item]
    views: list[str]
    inspection_camera: str
    inspection_xyz: list[float]
    sequence: list[str]
    order: list[str]
    routes: dict[str, str]
    mock: dict[str, str]
    speed_rad_s: float
    hover_m: float
    inspector: str = "mock"
    waypoints: dict[str, list[float]] = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)

    def item(self, name: str) -> Item:
        return next(item for item in self.items if item.name == name)


DEFAULT_STATION = Path(__file__).with_name("station.toml")


def load(path: Path = DEFAULT_STATION) -> Config:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    raw["items"] = [Item(**item) for item in raw["items"]]
    raw["cameras"] = {name: Camera(**cam) for name, cam in raw["cameras"].items()}
    cfg = Config(**raw)
    bricks = {o.name for o in cfg.items if o.kind == "brick"}
    plates = {o.name for o in cfg.items if o.kind == "plate"}
    if (
        len(bricks | plates) != len(cfg.items)
        or set(cfg.order) != bricks
        or len(cfg.order) != len(bricks)
        or (
            cfg.inspector == "mock"
            and (set(cfg.mock) != bricks or not set(cfg.mock.values()) <= cfg.routes.keys())
        )
        or not set(cfg.routes.values()) <= plates
    ):
        raise ValueError("Check the item names, pick order, mock results, and plate routes.")
    if not cfg.views or not {*cfg.views, cfg.inspection_camera} <= cfg.cameras.keys() - {"wrist"}:
        raise ValueError("Select tripod cameras for pose estimation and inspection.")
    for item in cfg.items:
        if item.shape not in {"box", "duplo_2x2x2"}:
            raise ValueError(f"Unknown shape {item.shape!r}.")
        if item.shape == "duplo_2x2x2" and (
            item.kind != "brick" or not np.allclose(item.size, [0.0318, 0.0318, 0.02375], atol=1e-7)
        ):
            raise ValueError("The 2x2x2 brick size must match the STL dimensions.")
        if np.shape(item.size) != (3,) or not np.all(np.asarray(item.size) > 0):
            raise ValueError(f"Set three positive side lengths for {item.name}.")
        if (
            np.shape(item.rgb) != (3,)
            or not np.all(np.asarray(item.rgb) >= 0)
            or max(item.rgb) > 1
            or sum(item.rgb) == 0
        ):
            raise ValueError(f"Use RGB values in the range [0, 1] for {item.name}.")
        if not 0 < item.hue_tol_deg <= 90 or not 0 <= item.min_saturation < 1:
            raise ValueError(f"Use hue_tol_deg in (0, 90] and min_saturation in [0, 1) for {item.name}.")
        high, low = max(item.rgb), min(item.rgb)
        if (high - low) / high < item.min_saturation:
            raise ValueError(f"The colour of {item.name} is too pale for its min_saturation.")
    if "wrist" not in cfg.cameras:
        raise ValueError("The station needs a wrist camera.")
    if (
        not np.isfinite([cfg.speed_rad_s, cfg.hover_m]).all()
        or cfg.speed_rad_s <= 0
        or cfg.hover_m <= 0
    ):
        raise ValueError("Set a positive arm speed and lift height.")
    return cfg
