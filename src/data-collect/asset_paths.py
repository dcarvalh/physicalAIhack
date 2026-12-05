"""Locate the collector assets from the source directory."""

from pathlib import Path

COLLECTOR_DIR = Path(__file__).resolve().parent
SCENE_ASSETS = COLLECTOR_DIR.parents[1] / "assets"
HDRI_DIR = COLLECTOR_DIR / "assets" / "hdri"
ARM_USD = COLLECTOR_DIR / "assets" / "so101" / "SO-ARM101-USD.usd"
STATION_ARM_USD = ARM_USD.with_name("station-arm.usda")
