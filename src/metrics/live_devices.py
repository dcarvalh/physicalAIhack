"""Live proof for the judges: the same PatchCore model on CPU, iGPU and NPU, side by side, with power and energy.

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    PYTHONPATH=src $PY -m metrics.live_devices               # ~30 s: idle power, then 6 s per device, then a table
    PYTHONPATH=src $PY -m metrics.live_devices --rounds 0    # keep cycling CPU -> iGPU -> NPU until Ctrl+C

Run it in a terminal next to the dashboard during Q&A. It prints, per device: median ms, inferences per second,
package watts and millijoules per inference above idle (Intel RAPL). Needs the arm loop stopped (or it competes).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from metrics.bench_models import PatchcoreRunner, Rapl, idle_watts, patchcore_xml, temp_c

BAR = "█"
NAMES = {"CPU": "CPU ", "GPU": "iGPU", "NPU": "NPU "}


def run_device(r: PatchcoreRunner, seconds: float, rapl: Rapl, idle_w):
    for _ in range(10):
        r.step()
    lat, j0, t0 = [], rapl.j(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        t = time.perf_counter()
        r.step()
        lat.append((time.perf_counter() - t) * 1e3)
    secs, j = time.perf_counter() - t0, rapl.between(j0, rapl.j())
    w = None if j is None else j / secs
    mj = None if j is None or idle_w is None else (j - idle_w * secs) * 1e3 / len(lat)
    return {"ms": float(np.median(lat)), "ips": len(lat) / secs, "w": w, "mj": mj, "c": temp_c()}


def table(res: dict, idle_w):
    best_mj = min((v["mj"] for v in res.values() if v.get("mj")), default=None)
    max_mj = max((v["mj"] for v in res.values() if v.get("mj")), default=1)
    print("\n  PatchCore defect check, one 256×256 view, same OpenVINO model on each engine")
    print(f"  idle package power {idle_w:.1f} W" if idle_w else "  (RAPL not readable: no power numbers)")
    print("  engine   median ms   per second   package W   mJ / inspection above idle")
    for d, v in res.items():
        if "error" in v:
            print(f"  {NAMES.get(d, d)}     error: {v['error']}")
            continue
        bar = BAR * max(1, round((v["mj"] or 0) / max_mj * 30)) if v.get("mj") else ""
        tag = "  ← least energy" if best_mj is not None and v.get("mj") == best_mj else ""
        w = f"{v['w']:9.1f}" if v["w"] is not None else "        –"
        mj = f"{v['mj']:7.0f}" if v["mj"] is not None else "      –"
        print(f"  {NAMES.get(d, d)}   {v['ms']:9.1f}   {v['ips']:10.0f}   {w}   {mj}  {bar}{tag}")
    cpu, npu = res.get("CPU", {}), res.get("NPU", {})
    if cpu.get("mj") and npu.get("mj"):
        print(f"\n  The NPU does the same inspection with {cpu['mj'] / npu['mj']:.0f}× less energy than the CPU.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devices", default="CPU,GPU,NPU")
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--idle-s", type=float, default=8)
    ap.add_argument("--rounds", type=int, default=1, help="0 = repeat until Ctrl+C")
    ap.add_argument("--patchcore", help="model.xml (default: vision.toml)")
    a = ap.parse_args()
    xml, size = patchcore_xml(a)
    rapl = Rapl()
    print(f"compiling {xml.parent.name} for {a.devices} ...", flush=True)
    runners = {}
    for d in a.devices.split(","):
        try:
            runners[d] = PatchcoreRunner(xml, d, size)
        except Exception as e:  # noqa: BLE001
            runners[d] = str(e).splitlines()[0][:80] if str(e) else type(e).__name__
    print(f"measuring idle power for {a.idle_s:.0f} s, hands off ...", flush=True)
    idle_w = idle_watts(rapl, a.idle_s)
    n = 0
    try:
        while a.rounds == 0 or n < a.rounds:
            res = {}
            for d, r in runners.items():
                if isinstance(r, str):
                    res[d] = {"error": r}
                    continue
                print(f"  running on {NAMES.get(d, d).strip()} for {a.seconds:.0f} s ...", flush=True)
                res[d] = run_device(r, a.seconds, rapl, idle_w)
            table(res, idle_w)
            n += 1
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
