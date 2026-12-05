"""Copy a LeRobot v3 dataset without some cameras.

Removes the camera's feature (info.json), its stats (stats.json and the
per-episode stats/video columns in meta/episodes) and its video files.
Everything else is copied unchanged.

    python drop_cameras.py ~/vla-recordings/place_360p ~/vla-recordings/place_2cam "table side camera"
"""

import argparse
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq

PREFIX = "observation.images."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("cameras", nargs="+", help="camera names as in the dataset, e.g. 'table side camera'")
    a = ap.parse_args()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    keys = [PREFIX + c for c in a.cameras]
    info = json.loads((a.src / "meta/info.json").read_text())
    missing = [k for k in keys if k not in info["features"]]
    if missing:
        raise SystemExit(f"not in dataset: {missing}; has {[k for k in info['features'] if k.startswith(PREFIX)]}")
    shutil.copytree(a.src, a.dst, ignore=lambda d, names: [n for n in names if n in keys])
    for k in keys:
        del info["features"][k]
    (a.dst / "meta/info.json").write_text(json.dumps(info, indent=4))
    stats_p = a.dst / "meta/stats.json"
    if stats_p.exists():
        stats = json.loads(stats_p.read_text())
        for k in keys:
            stats.pop(k, None)
        stats_p.write_text(json.dumps(stats, indent=4))
    for f in (a.dst / "meta/episodes").rglob("*.parquet"):
        t = pq.read_table(f)
        drop = [c for c in t.column_names if any(f"/{k}/" in c or c.endswith(f"/{k}") for k in keys)]
        pq.write_table(t.drop_columns(drop), f)
    print(f"dropped {keys} -> {a.dst}")


if __name__ == "__main__":
    main()
