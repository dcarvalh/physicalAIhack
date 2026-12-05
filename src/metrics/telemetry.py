"""1 Hz CSV logger: package / iGPU / platform power, NPU + iGPU busy %, temps, throttling.

sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj     # once per boot (or run this with sudo)
python telemetry.py --out runs/telemetry-$(date +%H%M).csv &   # leave running during benches and demo runs
Sources: CheckurAI tools/power_log.py, NeatPick sortops/metrics.py, Pix bench/power.py.
"""
import argparse
import csv
import glob
import time
from pathlib import Path


def rd(p, cast=float):
    try:
        return cast(Path(p).read_text().strip())
    except (OSError, ValueError):
        return None


def rapl_domains():
    """name -> (energy path, wrap). package-0 = CPU+iGPU+NPU, uncore ~ iGPU, psys = whole platform."""
    doms = {}
    for z in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
        name = rd(f"{z}/name", str)
        if name and name not in doms and rd(f"{z}/energy_uj") is not None:
            doms[name] = (f"{z}/energy_uj", rd(f"{z}/max_energy_range_uj") or 2**32)
    return doms


def thermal(kind):
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if rd(f"{z}/type", str) == kind:
            return f"{z}/temp"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"runs/telemetry-{time.strftime('%m%d-%H%M')}.csv")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    doms = rapl_domains()
    if not doms:
        print("no readable RAPL counters: sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj")
    pkg_t = thermal("x86_pkg_temp")
    npu_busy = "/sys/class/accel/accel0/device/npu_busy_time_us"
    gt_idle = next(iter(sorted(glob.glob("/sys/class/drm/card*/device/tile0/gt0/gtidle/idle_residency_ms"))), None)
    gt_freq = next(iter(sorted(glob.glob("/sys/class/drm/card*/device/tile0/gt0/freq0/act_freq"))), None)
    throttle = glob.glob("/sys/devices/system/cpu/cpu*/thermal_throttle/package_throttle_count")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cols = ["t"] + [f"{d}_W" for d in doms] + [f"{d}_J" for d in doms] + \
        ["pkg_C", "hot_C", "npu_pct", "gpu_pct", "gpu_mhz", "throttles"]
    prev = {d: rd(p) for d, (p, _) in doms.items()}
    total = {d: 0.0 for d in doms}
    p_npu, p_gt, p_t = rd(npu_busy), rd(gt_idle) if gt_idle else None, time.time()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        print(f"logging {list(doms)} -> {a.out}")
        while True:
            time.sleep(a.interval)
            now = time.time(); dt = now - p_t; p_t = now
            row = [round(now, 2)]
            watts = []
            for d, (p, wrap) in doms.items():
                e = rd(p)
                if e is None or prev[d] is None:
                    watts.append(None); continue
                de = e - prev[d] + (wrap if e < prev[d] else 0)
                prev[d] = e; total[d] += de / 1e6
                watts.append(round(de / 1e6 / dt, 2))
            row += watts + [round(total[d], 2) for d in doms]
            temps = [rd(z) for z in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
            temps = [t for t in temps if t is not None]
            row.append(rd(pkg_t) / 1000 if pkg_t and rd(pkg_t) else None)
            row.append(max(temps) / 1000 if temps else None)
            n = rd(npu_busy)
            row.append(None if n is None or p_npu is None else round(min(100, (n - p_npu) / 1e6 / dt * 100), 1)); p_npu = n
            g = rd(gt_idle) if gt_idle else None
            row.append(None if g is None or p_gt is None else round(max(0, 100 - (g - p_gt) / 1000 / dt * 100), 1)); p_gt = g
            row.append(rd(gt_freq) if gt_freq else None)
            row.append(sum(int(rd(t) or 0) for t in throttle))
            w.writerow(row); f.flush()


if __name__ == "__main__":
    main()
