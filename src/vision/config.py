"""Load vision.toml (or $VISION_CONFIG, or vision.local.toml next to it)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repo root (src/vision -> repo)


def path(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load(file: str | os.PathLike | None = None) -> dict:
    if file is None:
        file = os.environ.get("VISION_CONFIG")
    if file is None:
        local = HERE / "vision.local.toml"
        file = local if local.exists() else HERE / "vision.toml"
    with open(file, "rb") as f:
        return tomllib.load(f)
