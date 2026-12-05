"""Latency of the inspection models on CPU, GPU and NPU (static input, LATENCY hint, cached compile).

    python -m vision.bench_inspect [--n 200]

For energy (mJ per inference) use the team's ~/openvino-tools/bench.py on each model.xml.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import config as vconfig
from .inspector import compile_static


def bench(core, xml, device, size, n):
    t = time.perf_counter()
    m, dev = compile_static(core, xml, device, size)
    compile_s = time.perf_counter() - t
    if dev != device:
        return None
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(10):
        m([x])
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        m([x])
        ts.append((time.perf_counter() - t) * 1e3)
    return {"p50_ms": float(np.percentile(ts, 50)), "p99_ms": float(np.percentile(ts, 99)), "compile_s": compile_s}


def main() -> None:
    import openvino as ov

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    cfg = vconfig.load()
    core = ov.Core()
    size = int(cfg["crop"]["size"])
    models = {"patchcore": (vconfig.path(cfg["models"]["patchcore"]) / "model.xml", size)}
    cdir = vconfig.path(cfg["models"].get("classifier") or "")
    if cfg["models"].get("classifier") and (cdir / "classifier.json").exists():
        cm = json.loads((cdir / "classifier.json").read_text())
        models["classifier"] = (cdir / cm.get("model", "model.xml"), int(cm.get("input_size", size)))
    print(f"{'model':<11} {'device':<6} {'p50 ms':>8} {'p99 ms':>8} {'compile s':>10}")
    results = {}
    for name, (xml, s) in models.items():
        for dev in ("CPU", "GPU", "NPU"):
            if not any(d.startswith(dev) for d in core.available_devices):
                continue
            r = bench(core, xml, dev, s, a.n)
            results[f"{name}/{dev}"] = r
            print(f"{name:<11} {dev:<6} " + (f"{r['p50_ms']:8.2f} {r['p99_ms']:8.2f} {r['compile_s']:10.2f}"
                                              if r else "  compile failed (fell back to CPU)"))
    out = vconfig.path("runs/bench_inspect.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
