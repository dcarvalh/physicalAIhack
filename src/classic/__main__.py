"""Run the station from the workspace root with python -m classic."""

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .motion import Station

from .config import Config, load


def capture_views(cfg: Config, station: "Station", folder: Path) -> None:
    import numpy as np
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for name in cfg.cameras:
        frame = station.capture(name)
        Image.fromarray(frame.rgb).save(folder / f"{name}.png")
        if frame.depth is not None:
            np.save(folder / f"{name}-depth.npy", frame.depth)
        data = {
            "intrinsics": frame.intrinsics,
            "origin": frame.origin.tolist(),
            "optical_axes": frame.axes.tolist(),
        }
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort colored bricks on the SO-101 station.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("station.toml"))
    parser.add_argument("--calibration", type=Path, help="Camera calibration JSON file.")
    parser.add_argument("--backend", choices=["sim", "real"])
    parser.add_argument("--estimator", help="Use plane, box, or a module:function.")
    parser.add_argument("--view", action="store_true", help="Open the MuJoCo viewer.")
    parser.add_argument(
        "--capture", type=Path, metavar="DIR", help="Save all camera views and exit."
    )
    args = parser.parse_args()
    cfg = load(args.config)
    cfg = replace(
        cfg, backend=args.backend or cfg.backend, estimator=args.estimator or cfg.estimator
    )
    if args.calibration:
        from .calibration import load_calibration

        cfg = load_calibration(cfg, args.calibration)
    if sys.platform.startswith("linux") and not args.view:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if cfg.backend == "sim":
        from .sim import Sim

        station = Sim(cfg, args.view)
    elif cfg.backend == "real":
        if args.view:
            parser.error("--view requires the simulation backend.")
        from .hardware import Hardware

        station = Hardware(cfg)
    else:
        parser.error("Select the sim or real backend.")
    from .task import sort

    with station:
        if args.capture:
            capture_views(cfg, station, args.capture)
        else:
            print(json.dumps([asdict(r) for r in sort(cfg, station)], indent=2))


if __name__ == "__main__":
    main()
