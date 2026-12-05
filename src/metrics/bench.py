"""Latency + energy + compile time for one IR on every device.

python bench.py models/patchcore/model.xml [--n 100] [--idle-s 60] [--gpu-f32] [--turbo]
Needs: sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj   (once per boot)
Sources: Pix bench/benchmark.py + bench/power.py.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import openvino as ov

RAPL = Path("/sys/class/powercap/intel-rapl:0")


def energy_j():
    try:
        return int((RAPL / "energy_uj").read_text()) / 1e6
    except (OSError, ValueError):
        return None


def joules_between(e0, e1):
    if e0 is None or e1 is None:
        return None
    d = e1 - e0
    if d < 0:
        d += int((RAPL / "max_energy_range_uj").read_text()) / 1e6
    return d


def max_temp_c():
    temps = []
    for z in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            temps.append(int(z.read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def idle_watts(seconds):
    e0, t0 = energy_j(), time.perf_counter()
    time.sleep(seconds)
    j = joules_between(e0, energy_j())
    return None if j is None else j / (time.perf_counter() - t0)


def config_for(device, a):
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if device == "GPU" and a.gpu_f32:
        cfg["INFERENCE_PRECISION_HINT"] = "f32"   # PatchCore distances overflow in FP16 (NeatPick)
    if device == "NPU" and a.turbo:
        cfg["NPU_TURBO"] = True
    return cfg


def compile_s(xml, device, cfg, cache):
    core = ov.Core()
    if cache:
        core.set_property({"CACHE_DIR": cache})
    t = time.perf_counter()
    cm = core.compile_model(core.read_model(xml), device, cfg)
    return time.perf_counter() - t, cm


def random_inputs(cm):
    rng = np.random.default_rng(0)
    feeds = {}
    for p in cm.inputs:
        shape, dt = tuple(p.shape), p.get_element_type().to_dtype()  # raises on dynamic shape: reshape first
        feeds[p.get_any_name()] = rng.random(shape).astype(dt) if np.issubdtype(dt, np.floating) else np.zeros(shape, dt)
    return feeds


def bench(xml, device, a, idle_w):
    cfg = config_for(device, a)
    with tempfile.TemporaryDirectory() as cache:
        cold, _ = compile_s(xml, device, cfg, None)
        compile_s(xml, device, cfg, cache)
        warm, cm = compile_s(xml, device, cfg, cache)
    req = cm.create_infer_request()
    x = random_inputs(cm)
    for _ in range(10):
        req.infer(x)
    out = req.infer(x)
    finite = all(np.all(np.isfinite(v)) for v in out.values() if np.issubdtype(np.asarray(v).dtype, np.floating))
    times, e0, t0 = [], energy_j(), time.perf_counter()
    for _ in range(a.n):
        t = time.perf_counter()
        req.infer(x)
        times.append((time.perf_counter() - t) * 1000)
    secs, j = time.perf_counter() - t0, joules_between(e0, energy_j())
    return {
        "model": str(xml), "device": device, "config": cfg,
        "p50_ms": round(float(np.percentile(times, 50)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "compile_cold_s": round(cold, 2), "compile_cached_s": round(warm, 3),
        "watts": None if j is None else round(j / secs, 1),
        "mj_per_inf": None if j is None else round(j * 1000 / a.n, 1),
        "net_mj_per_inf": None if j is None or idle_w is None else round((j - idle_w * secs) * 1000 / a.n, 1),
        "max_c": max_temp_c(), "outputs_finite": bool(finite),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--idle-s", type=float, default=0)
    ap.add_argument("--devices", default="CPU,GPU,NPU")
    ap.add_argument("--gpu-f32", action="store_true")
    ap.add_argument("--turbo", action="store_true")
    a = ap.parse_args()
    avail = ov.Core().available_devices
    idle_w = idle_watts(a.idle_s) if a.idle_s else None
    print(f"devices {avail}; idle {idle_w} W")
    rows = []
    for d in a.devices.split(","):
        if d not in avail:
            print(f"{d}: not available"); continue
        try:
            r = bench(a.xml, d, a, idle_w)
        except Exception as e:  # a device that can't compile it is a result too
            r = {"model": str(a.xml), "device": d, "error": str(e).splitlines()[0][:200]}
        rows.append(r)
        print(json.dumps(r))
        time.sleep(20)  # let heat settle before the next device
    out = Path("runs/bench"); out.mkdir(parents=True, exist_ok=True)
    (out / f"bench-{time.strftime('%m%d-%H%M%S')}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
