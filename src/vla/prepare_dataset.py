"""Turn one or more Physical AI Studio datasets into one cleaned LeRobot dataset.

Preprocessing:
  * rename cameras to overhead / wrist / side (Studio names have spaces, one a trailing space)
  * resize every frame to --size (default 640x360, same 16:9 view, no crop) with the same
    function the robot runtime uses (common.resize_frame)
  * trim idle frames at the start of each episode, cap the still "hold" at the end
  * drop episodes by index or if shorter than --min-frames after trimming
  * keep each frame's task text; stats (incl. quantiles for Pi0.5) are recomputed

Run with Studio's Python (has LeRobot 0.7.0, same as the Modal trainer):
  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  $PY src/vla/prepare_dataset.py --src present --name present_v1
  $PY src/vla/prepare_dataset.py --src present place --name sort_v1 --exclude present:3,7
--src takes Studio dataset names (looked up via the Studio API/DB dir) or paths.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAMERAS, DEFAULT_SIZE, IMAGE_PREFIX, STUDIO_CAMERA_MAP, resize_frame  # noqa: E402

STUDIO_DATASETS = Path.home() / ".local/share/physicalai/datasets"
STUDIO_API = "http://localhost:7860/api"
DEFAULT_OUT = Path.home() / "vla-data"


def resolve_src(name: str) -> Path:
    p = Path(name).expanduser()
    if (p / "meta/info.json").exists():
        return p
    try:
        projects = json.load(urllib.request.urlopen(f"{STUDIO_API}/projects", timeout=5))
        for proj in projects:
            for ds in proj.get("datasets", []):
                if ds["name"] == name:
                    return STUDIO_DATASETS / ds["id"]
    except OSError as e:
        sys.exit(f"'{name}' is not a dataset dir and the Studio API is unreachable ({e})")
    sys.exit(f"No Studio dataset named '{name}'")


def keep_range(actions: np.ndarray, thresh: float, lead: int, tail: int) -> tuple[int, int]:
    """[start, end) after trimming leading idle and capping the trailing hold."""
    n = len(actions)
    moving = np.where(np.abs(np.diff(actions, axis=0)).max(axis=1) > thresh)[0]
    if len(moving) == 0:
        return 0, 0
    return max(0, moving[0] - lead), min(n, moving[-1] + 1 + tail)


class FrameSource(torch.utils.data.Dataset):
    """Decodes + resizes source frames in DataLoader workers."""

    def __init__(self, src, indices, cam_keys, size):
        self.src, self.indices, self.cam_keys, self.size = src, indices, cam_keys, size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        item = self.src[int(self.indices[i])]
        out = {
            "observation.state": item["observation.state"].numpy().astype(np.float32),
            "action": item["action"].numpy().astype(np.float32),
            "task": item["task"],
        }
        for src_key, cam in self.cam_keys.items():
            img = (item[src_key].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            out[IMAGE_PREFIX + cam] = resize_frame(img, self.size)
        return out


def parse_exclude(spec: str | None, srcs: list[str]) -> dict[str, set[int]]:
    out = {s: set() for s in srcs}
    if not spec:
        return out
    for part in spec.split(";"):
        name, _, eps = part.partition(":")
        if name not in out:
            sys.exit(f"--exclude names unknown source '{name}' (sources: {srcs})")
        out[name] |= {int(e) for e in eps.split(",") if e}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="Studio dataset names or dataset dirs")
    ap.add_argument("--name", required=True, help="output dataset name")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}", help="WxH, default 640x360")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    ap.add_argument("--exclude", help="episodes to drop, e.g. 'present:3,7;place:0'")
    ap.add_argument("--idle-thresh", type=float, default=0.5, help="action change per frame counted as motion")
    ap.add_argument("--lead-frames", type=int, default=5, help="idle frames kept before first motion")
    ap.add_argument("--tail-frames", type=int, default=30, help="still frames kept after last motion (hold)")
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--min-frames", type=int, default=60, help="drop episodes shorter than this after trim")
    ap.add_argument("--max-episodes", type=int, help="debug: only the first N kept episodes")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    size = tuple(int(v) for v in args.size.lower().split("x"))
    out = args.out_root / args.name
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    exclude = parse_exclude(args.exclude, args.src)

    dst = None
    report = {"sources": [], "size": list(size), "cameras": args.cameras, "args": vars(args) | {"out_root": str(args.out_root)}}
    kept_total = 0
    t0 = time.time()
    for src_name in args.src:
        root = resolve_src(src_name)
        src = LeRobotDataset(f"local/{root.name}", root=root)
        by_short = {STUDIO_CAMERA_MAP.get(k[len(IMAGE_PREFIX):], k[len(IMAGE_PREFIX):].strip()): k for k in src.meta.camera_keys}
        missing = [c for c in args.cameras if c not in by_short]
        if missing:
            sys.exit(f"{src_name}: missing cameras {missing}; has {list(by_short)}")
        cam_keys = {by_short[c]: c for c in args.cameras}
        names = src.meta.features["action"]["names"]

        if dst is None:
            feats = {
                "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
                "action": {"dtype": "float32", "shape": (len(names),), "names": names},
            }
            for c in args.cameras:
                feats[IMAGE_PREFIX + c] = {
                    "dtype": "video", "shape": (size[1], size[0], 3), "names": ["height", "width", "channels"]}
            dst = LeRobotDataset.create(
                repo_id=f"local/{args.name}", fps=src.meta.fps, features=feats, root=out,
                robot_type=src.meta.robot_type, use_videos=True, image_writer_threads=8)
        elif src.meta.fps != dst.meta.fps:
            sys.exit(f"{src_name}: fps {src.meta.fps} != {dst.meta.fps}")

        df = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet")))
        df = df.sort_values("index")
        src_report = {"name": src_name, "root": str(root), "episodes": []}
        for ep, g in df.groupby("episode_index"):
            n = len(g)
            s, e = (0, n) if args.no_trim else keep_range(
                np.stack(g["action"].values), args.idle_thresh, args.lead_frames, args.tail_frames)
            info = {"src_episode": int(ep), "frames": n, "keep": [int(s), int(e)]}
            if ep in exclude[src_name]:
                info["dropped"] = "excluded"
            elif e - s < args.min_frames:
                info["dropped"] = f"too short ({e - s})"
            elif args.max_episodes and kept_total >= args.max_episodes:
                info["dropped"] = "max-episodes"
            src_report["episodes"].append(info)
            if "dropped" in info:
                print(f"[{src_name}] ep {ep}: dropped ({info['dropped']})")
                continue
            idx = g["index"].values[s:e]
            loader = torch.utils.data.DataLoader(
                FrameSource(src, idx, cam_keys, size), batch_size=None, shuffle=False,
                num_workers=args.workers, prefetch_factor=4 if args.workers else None)
            for frame in loader:
                dst.add_frame(frame)
            dst.save_episode()
            info["dst_episode"] = kept_total
            kept_total += 1
            print(f"[{src_name}] ep {ep}: kept {s}:{e} of {n} -> episode {kept_total - 1} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        report["sources"].append(src_report)

    if dst is None or kept_total == 0:
        sys.exit("nothing kept")
    dst.finalize()
    report["episodes"] = kept_total
    report["frames"] = dst.meta.total_frames
    report["fps"] = dst.meta.fps
    report["tasks"] = list(dst.meta.tasks.index)
    (out / "prep_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}: {kept_total} episodes, {dst.meta.total_frames} frames, "
          f"tasks {list(dst.meta.tasks.index)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
