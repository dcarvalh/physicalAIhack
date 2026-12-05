"""Turn one Isaac Sim episode (src/data-collect HDF5) into an MP4 the dashboard plays as the digital twin.

    python src/dashboard/sim_video.py captures/station-120/episode-0001.h5            # -> docs/videos/isaac_episode.mp4
    python src/dashboard/sim_video.py EP.h5 --view side_rgb --out docs/videos/isaac_side.mp4

Needs h5py, numpy and opencv (the Isaac / export environment has them). docs/videos/ is the only
folder where .gitignore lets videos into the repo; keep the file small (default 640 px wide, ~20 s).
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", type=Path)
    ap.add_argument("--view", default="overhead_rgb", help="side_rgb | overhead_rgb | wrist_rgb")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/videos/isaac_episode.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=int, default=0, help="default: the episode's own fps")
    a = ap.parse_args()
    with h5py.File(a.episode, "r") as f:
        frames = f[a.view]
        meta = json.loads(f.attrs.get("metadata", "{}"))
        fps = a.fps or int(meta.get("fps", 30))
        h, w = frames.shape[1:3]
        size = (a.width, round(h * a.width / w / 2) * 2)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if not vw.isOpened():  # OpenCV without H.264: mp4v still plays in Chrome on most systems
            vw = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for rgb in frames:
            vw.write(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), size, interpolation=cv2.INTER_AREA))
        vw.release()
    print(f"{len(frames)} frames at {fps} fps -> {a.out}")


if __name__ == "__main__":
    main()
