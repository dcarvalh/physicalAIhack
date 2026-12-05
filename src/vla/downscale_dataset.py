"""Copy a LeRobot v3 dataset with its videos downscaled (default 640x360).

Everything else stays as it is: camera names (Studio's runtime matches them),
tasks, episodes, frame timestamps. Only the video files are re-encoded (AV1,
same GOP/CRF as LeRobot) and info.json's image shapes are updated. Smaller
videos decode much faster, so remote training is no longer bound by decoding.

    python downscale_dataset.py ~/vla-recordings/place ~/vla-recordings/place_360p
"""

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av


def reencode(src: Path, dst: Path, w: int, h: int, opts: dict) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        ist = inp.streams.video[0]
        ost = out.add_stream("libsvtav1", rate=ist.average_rate)
        ost.width, ost.height, ost.pix_fmt = w, h, "yuv420p"
        ost.time_base = ist.time_base
        ost.options = opts
        for frame in inp.decode(ist):
            f = frame.reformat(width=w, height=h, format="yuv420p")
            f.pts, f.time_base = frame.pts, frame.time_base
            for pkt in ost.encode(f):
                out.mux(pkt)
            n += 1
        for pkt in ost.encode():
            out.mux(pkt)
    return n


def count(p: Path) -> int:
    with av.open(str(p)) as c:
        return sum(1 for _ in c.decode(video=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    t0 = time.time()
    shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns("videos"))
    info = json.loads((a.src / "meta/info.json").read_text())
    vids = sorted((a.src / "videos").rglob("*.mp4"))
    jobs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for v in vids:
            key = v.relative_to(a.src / "videos").parts[0]
            vi = info["features"][key]["info"]
            opts = {"g": str(vi.get("video.g", 2)), "crf": str(vi.get("video.crf", 30)),
                    "preset": str(vi.get("video.preset", 12))}
            jobs.append((v, ex.submit(reencode, v, a.dst / v.relative_to(a.src), w, h, opts)))
        for v, fut in jobs:
            n = fut.result()
            print(f"{n:6d} frames  {v.relative_to(a.src)}", flush=True)
    # Frame counts must match the source exactly (timestamps index into them).
    bad = [v for v, fut in jobs if count(v) != fut.result()]
    if bad:
        raise SystemExit(f"frame count mismatch: {bad}")
    for k, f in info["features"].items():
        if f.get("dtype") == "video":
            f["shape"] = [h, w, 3]
            f["info"]["video.height"], f["info"]["video.width"] = h, w
    (a.dst / "meta/info.json").write_text(json.dumps(info, indent=4))
    print(f"done {len(vids)} videos in {time.time() - t0:.0f}s -> {a.dst}")


if __name__ == "__main__":
    main()
