"""Run OpenVINO's own benchmark_app on our models, per device: numbers Intel engineers know how to read.

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    PYTHONPATH=src $PY -m metrics.ov_benchmark_app --md docs/efficiency_20261205/BENCHMARK_APP.md
    PYTHONPATH=src $PY -m metrics.ov_benchmark_app --model some.xml:1,3,256,256 --devices GPU,NPU

Default: PatchCore (vision.toml model, static 1x3x256x256) on CPU, GPU and NPU, latency hint, 15 s each.
Every --model is path[:shape]; shape is needed for dynamic-shape models (the NPU needs static shapes).
Writes runs/bench/benchmark_app-<time>.json and, with --md, a markdown table with the exact commands.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = {"Median": "median_ms", "Average": "avg_ms", "Min": "min_ms", "Max": "max_ms", "Throughput": "fps"}


def find_tool() -> str | None:
    side = Path(sys.executable).with_name("benchmark_app")
    return str(side) if side.exists() else shutil.which("benchmark_app")


def parse(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        for k, v in KEYS.items():
            m = re.search(rf"\b{k}:\s*([0-9.]+)\s*(us|ms|FPS)?", line)
            if m and v not in out:
                val = float(m.group(1))
                out[v] = round(val / 1000, 3) if m.group(2) == "us" else val   # recent versions print us
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="path[:shape], e.g. models/patchcore/model.xml:1,3,256,256")
    ap.add_argument("--devices", default="CPU,GPU,NPU")
    ap.add_argument("--seconds", type=int, default=15)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()

    tool = find_tool()
    if not tool:
        sys.exit("benchmark_app not found (it ships with the openvino pip package; use Studio's venv python)")
    models = a.model
    if not models:
        sys.path.insert(0, str(ROOT / "src"))
        from vision import config as vconfig
        cfg = vconfig.load()
        size = int(cfg["crop"]["size"])
        models = [f"{vconfig.path(cfg['models']['patchcore']) / 'model.xml'}:1,3,{size},{size}"]

    rows = []
    for spec in models:
        path, _, shape = spec.rpartition(":")
        if not re.fullmatch(r"[0-9,]+", shape):
            path, shape = spec, ""
        for dev in a.devices.split(","):
            cmd = [tool, "-m", path, "-d", dev, "-hint", "latency", "-t", str(a.seconds)]
            if shape:
                cmd += ["-shape", f"[{shape}]"]
            if dev == "GPU" and "patchcore" in path:
                cmd += ["-infer_precision", "f32"]   # PatchCore distances overflow in FP16 on the GPU
            t = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True)
            row = {"model": Path(path).parent.name + "/" + Path(path).name, "device": dev,
                   "cmd": " ".join(["benchmark_app"] + cmd[1:]), "wall_s": round(time.perf_counter() - t, 1),
                   **parse(p.stdout)}
            if p.returncode != 0 or "median_ms" not in row:
                err = (p.stderr or p.stdout).strip().splitlines()
                row["error"] = next((ln for ln in reversed(err) if "rror" in ln), err[-1] if err else "failed")[:200]
            print(json.dumps(row), flush=True)
            rows.append(row)

    out = ROOT / "runs/bench" / f"benchmark_app-{time.strftime('%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")
    if a.md:
        L = [f"# OpenVINO benchmark_app ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Latency hint, {a.seconds} s per run. Made by `src/metrics/ov_benchmark_app.py`.", "",
             "| Model | Device | Median ms | Avg ms | Min ms | Max ms | FPS |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            if "error" in r:
                L.append(f"| {r['model']} | {r['device']} | error: {r['error'][:70]} | | | | |")
            else:
                L.append(f"| {r['model']} | {r['device']} | {r.get('median_ms')} | {r.get('avg_ms')} | {r.get('min_ms')} | "
                         f"{r.get('max_ms')} | {r.get('fps')} |")
        L += ["", "Commands (copy to reproduce):", "", "```bash"] + [r["cmd"] for r in rows] + ["```", ""]
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text("\n".join(L))
        print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
