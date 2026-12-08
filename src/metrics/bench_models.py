"""Latency + energy of OUR models on each Intel device, for the System efficiency score.

Run on the robot laptop with the arm idle and Studio closed (it uses the iGPU), with Studio's venv:

    sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj          # once per boot
    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    PYTHONPATH=src $PY -m metrics.bench_models --md docs/efficiency/RESULTS.md
    PYTHONPATH=src $PY -m metrics.bench_models --only soak --soak 600 --md docs/efficiency/SOAK.md

Parts (--only, comma list; default policy,patchcore,concurrent):
  policy      VLA pick + place exports (SmolVLA by default; Pi0.5 with --pick-model/--place-model) (FP16, plus any INT8 variant Studio made) on CPU and GPU (iGPU):
              ms per 50-action chunk, net mJ per chunk, load time, model size. Inputs as sort_cycle feeds them:
              raw 1280x720 uint8 frames for each camera, 6 joint values, the task text.
  compile     start-up: each policy IR compiled on the iGPU cold, then from OpenVINO's model cache (CACHE_DIR).
  patchcore   models/patchcore (vision.toml) on CPU, GPU (f32 hint) and NPU: ms and net mJ per view.
  concurrent  policy on the iGPU and PatchCore on the NPU at the same time (the loop's device split): do they
              slow each other down?
  soak        policy chunk + 4 PatchCore views back to back for --soak seconds (far above the loop's real duty
              cycle): per-minute p50/p99, package W, temperature, throttle events.

Energy: RAPL package-0 (CPU + iGPU + NPU), idle power measured first (--idle-s) and subtracted, so "net mJ" is what
the inference costs. Writes runs/bench/models-<time>.json (everything), runs/bench/bench-<time>.json (PatchCore
rows, which the dashboard's device table reads) and, with --md, a markdown table for the slides.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODELS = Path("~/.local/share/physicalai/models").expanduser()
PICK_ID = "8a4d0568-99a6-4d08-97e7-2f7dbe269040"    # smolvla_pick_2cam_v1, as sort_master.py
PLACE_ID = "cee317ce-d36e-421a-84d5-c0b5e4ab2abb"   # smolvla_place_2cam_v1
TASKS = {"pick": "pick up a brick", "place": "place the brick on the green plate"}
STUDIO_CAM = {"overhead": "overhead camera ", "wrist": "end effector cam", "side": "table side camera"}


# ------------------------------------------------------------------------------------------------ sysfs readers
def _rd(p, cast=float):
    try:
        return cast(Path(p).read_text().strip())
    except (OSError, ValueError, TypeError):
        return None


class Rapl:
    """RAPL package energy counter (CPU + iGPU + NPU on Core Ultra), in joules, wrap-safe."""

    def __init__(self):
        self.path = self.wrap = None
        for z in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            if (_rd(f"{z}/name", str) or "").startswith("package") and _rd(f"{z}/energy_uj") is not None:
                self.path, self.wrap = f"{z}/energy_uj", (_rd(f"{z}/max_energy_range_uj") or 2**32) / 1e6
                break

    @property
    def ok(self) -> bool:
        return self.path is not None

    def j(self):
        v = _rd(self.path) if self.path else None
        return None if v is None else v / 1e6

    def between(self, j0, j1):
        if j0 is None or j1 is None:
            return None
        return j1 - j0 + (self.wrap if j1 < j0 else 0)


def temp_c():
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if _rd(f"{z}/type", str) == "x86_pkg_temp":
            t = _rd(f"{z}/temp")
            return None if t is None else t / 1000
    temps = [t for t in (_rd(p) for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")) if t]
    return max(temps) / 1000 if temps else None


def crit_c():
    """CPU critical temperature (Tjmax), for thermal headroom = crit - max measured."""
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if _rd(f"{h}/name", str) == "coretemp":
            v = _rd(f"{h}/temp1_crit")
            if v:
                return v / 1000
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if _rd(f"{z}/type", str) == "x86_pkg_temp":
            for t in glob.glob(f"{z}/trip_point_*_type"):
                if _rd(t, str) == "critical":
                    v = _rd(t.replace("_type", "_temp"))
                    return v / 1000 if v else None
    return None


def throttles():
    return sum(int(_rd(p) or 0) for p in glob.glob("/sys/devices/system/cpu/cpu*/thermal_throttle/package_throttle_count"))


def idle_watts(rapl: Rapl, seconds: float):
    if not rapl.ok or seconds <= 0:
        return None
    j0, t0 = rapl.j(), time.perf_counter()
    time.sleep(seconds)
    j = rapl.between(j0, rapl.j())
    return None if j is None else j / (time.perf_counter() - t0)


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 2) if xs else None


def measure(step, n: int, rapl: Rapl, idle_w, warm: int = 3) -> dict:
    """Time n calls of step() after warm calls; energy over the timed calls only."""
    for _ in range(warm):
        step()
    times, t_start, j0, c0 = [], time.perf_counter(), rapl.j(), temp_c()
    for _ in range(n):
        t = time.perf_counter()
        step()
        times.append((time.perf_counter() - t) * 1e3)
    secs, j = time.perf_counter() - t_start, rapl.between(j0, rapl.j())
    return {
        "n": n, "p50_ms": pct(times, 50), "p95_ms": pct(times, 95), "p99_ms": pct(times, 99),
        "mean_ms": round(float(np.mean(times)), 2),
        "watts": None if j is None else round(j / secs, 1),
        "mj_per_inf": None if j is None else round(j * 1e3 / n, 1),
        "net_mj_per_inf": None if j is None or idle_w is None else round((j - idle_w * secs) * 1e3 / n, 1),
        "temp_start_c": c0, "temp_end_c": temp_c(),
    }


def dir_mb(d: Path) -> float:
    return round(sum(p.stat().st_size for p in Path(d).rglob("*") if p.is_file() and p.suffix in (".bin", ".xml")) / 1e6, 1)


# ------------------------------------------------------------------------------------------------ policies
def policy_variants(export: Path, extra: list[str]) -> list[tuple[str, Path]]:
    """FP16 export plus every other dir with a manifest.json under the model's exports/ (Studio's INT8 variant)."""
    if not (export / "manifest.json").exists():
        return []
    out, seen = [("fp16", export)], {export.resolve()}
    for m in sorted(export.parent.rglob("manifest.json")):   # exports/openvino/variants/int8, exports/<other>
        d = m.parent
        if d.resolve() not in seen and any(d.glob("*.xml")):   # skip exports/torch
            seen.add(d.resolve())
            rel = d.relative_to(export) if d.is_relative_to(export) else d.relative_to(export.parent)
            out.append((str(rel).removeprefix("variants/"), d))
    for e in extra:
        d = Path(e).expanduser()
        if d.resolve() not in seen:
            out.append((d.name, d))
    return out


def policy_family(path: Path) -> str:
    """'pi05' / 'smolvla' / 'act' from the export's manifest (or its path)."""
    try:
        txt = (Path(path) / "manifest.json").read_text().lower()
    except OSError:
        txt = ""
    for fam in ("pi05", "smolvla", "act"):
        if f'"{fam}"' in txt or fam in str(path).lower():
            return fam
    return "policy"


def policy_obs(cams: list[str], task: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = {"state": rng.uniform(-30, 30, (1, 6)).astype(np.float32), "task": [task]}
    for c in cams:
        x[f"images.{STUDIO_CAM[c]}"] = rng.integers(0, 255, (1, 720, 1280, 3), dtype=np.uint8)
    return x


class PolicyRunner:
    def __init__(self, path: Path, device: str, cams: list[str], task: str):
        from physicalai.inference import InferenceModel
        t = time.perf_counter()
        self.model = InferenceModel(str(path), backend="openvino", device=device)   # never "auto" (= CPU)
        self.load_s = round(time.perf_counter() - t, 1)
        self.obs = policy_obs(cams, task)
        self.last = None

    def step(self):
        self.model.reset()
        self.last = np.asarray(self.model.predict_action_chunk(self.obs), dtype=float)

    def close(self):
        if hasattr(self.model, "close"):
            self.model.close()


def bench_policies(a, rapl, idle_w) -> list[dict]:
    rows = []
    for name, mid in (("pick", PICK_ID), ("place", PLACE_ID)):
        export = Path(getattr(a, f"{name}_model")).expanduser() if getattr(a, f"{name}_model") else MODELS / mid / "exports/openvino"
        extra = [e.split("=", 1)[1] for e in a.int8 if e.startswith(f"{name}=")]   # --int8 pick=<dir>
        extra += [e for e in a.int8 if "=" not in e and name in a.int8_for]
        variants = policy_variants(export, extra)
        if not variants:
            print(f"{name}: no export at {export}; skipped", flush=True)
            continue
        if not any("int8" in v.lower() for v, _ in variants):
            print(f"{name}: no INT8 variant under {export.parent} (Studio model page -> Optimize -> Optimize to INT8)",
                  flush=True)
        for label, path in variants:
            for dev in a.policy_devices.split(","):
                row = {"part": "policy", "model": f"{policy_family(path)}_{name}", "variant": label, "device": dev,
                       "path": str(path), "size_mb": dir_mb(path)}
                try:
                    r = PolicyRunner(path, dev, a.cams.split(","), TASKS[name])
                    n = a.n_policy if dev != "CPU" else max(5, a.n_policy // 3)
                    row.update(load_s=r.load_s, **measure(r.step, n, rapl, idle_w))
                    row["chunk_shape"] = list(r.last.shape)
                    row["finite"] = bool(np.all(np.isfinite(r.last)))
                    r.close()
                except Exception as e:  # noqa: BLE001  a device that can't run it is a result too
                    row["error"] = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                print(json.dumps(row), flush=True)
                rows.append(row)
                time.sleep(a.cool_s)
    return rows


# ------------------------------------------------------------------------------------------------ PatchCore
class PatchcoreRunner:
    def __init__(self, xml: Path, device: str, size: int):
        import openvino as ov
        from vision.inspector import add_unclamped_outputs   # same graph as the loop (score = "brick")
        core = ov.Core()
        if device not in core.available_devices:
            raise RuntimeError(f"{device} not in {core.available_devices}")
        model = core.read_model(str(xml))
        add_unclamped_outputs(model)
        model.reshape({model.inputs[0]: [1, 3, size, size]})
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "GPU":
            cfg["INFERENCE_PRECISION_HINT"] = "f32"   # PatchCore distances overflow in FP16
        t = time.perf_counter()
        cm = core.compile_model(model, device, cfg)   # no cache: this is the cold compile
        self.compile_s = round(time.perf_counter() - t, 2)
        self.req = cm.create_infer_request()
        self.x = np.random.default_rng(0).random((1, 3, size, size)).astype(np.float32)

    def step(self):
        self.req.infer({0: self.x})


def patchcore_xml(a) -> tuple[Path, int]:
    from vision import config as vconfig
    cfg = vconfig.load()
    xml = Path(a.patchcore).expanduser() if a.patchcore else vconfig.path(cfg["models"]["patchcore"]) / "model.xml"
    return xml, int(cfg["crop"]["size"])


def bench_patchcore(a, rapl, idle_w) -> list[dict]:
    xml, size = patchcore_xml(a)
    if not xml.exists():
        print(f"patchcore: no {xml}; skipped", flush=True)
        return []
    rows = []
    for dev in a.patchcore_devices.split(","):
        row = {"part": "patchcore", "model": str(xml), "variant": "fp16", "device": dev, "size_mb": dir_mb(xml.parent)}
        try:
            r = PatchcoreRunner(xml, dev, size)
            row.update(compile_s=r.compile_s, **measure(r.step, a.n_patchcore, rapl, idle_w, warm=10))
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
        print(json.dumps(row), flush=True)
        rows.append(row)
        time.sleep(a.cool_s)
    return rows


# ------------------------------------------------------------------------------------------------ compile cache
def bench_compile(a, rapl, idle_w) -> list[dict]:
    """Start-up cost: compile each policy IR on the iGPU cold, then again with OpenVINO's model cache (CACHE_DIR)."""
    import tempfile
    import openvino as ov
    rows = []
    for name, mid in (("pick", PICK_ID), ("place", PLACE_ID)):
        given = getattr(a, f"{name}_model")
        export = Path(given).expanduser() if given else MODELS / mid / "exports/openvino"
        xmls = sorted(export.glob("*.xml"), key=lambda p: p.with_suffix(".bin").stat().st_size if p.with_suffix(".bin").exists() else 0)
        if not xmls:
            print(f"compile: no IR in {export}; skipped", flush=True)
            continue
        xml = xmls[-1]   # the network (biggest .bin), not a tokenizer
        for dev in a.compile_devices.split(","):
            row = {"part": "compile", "model": f"{policy_family(export)}_{name}", "device": dev, "xml": xml.name,
                   "size_mb": round(xml.with_suffix(".bin").stat().st_size / 1e6, 1) if xml.with_suffix(".bin").exists() else None}
            try:
                core = ov.Core()
                t = time.perf_counter(); core.compile_model(core.read_model(str(xml)), dev); row["cold_s"] = round(time.perf_counter() - t, 2)
                with tempfile.TemporaryDirectory() as cache:
                    c1 = ov.Core(); c1.set_property({"CACHE_DIR": cache})
                    t = time.perf_counter(); c1.compile_model(str(xml), dev); row["first_with_cache_s"] = round(time.perf_counter() - t, 2)
                    c2 = ov.Core(); c2.set_property({"CACHE_DIR": cache})
                    t = time.perf_counter(); c2.compile_model(str(xml), dev); row["cached_s"] = round(time.perf_counter() - t, 2)
                row["speedup"] = round(row["cold_s"] / max(row["cached_s"], 1e-3), 1)
            except Exception as e:  # noqa: BLE001
                row["error"] = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ concurrent + soak
def bench_concurrent(a, rapl, idle_w) -> list[dict]:
    """Policy on GPU and PatchCore on NPU in two threads for --concurrent-s seconds (OpenVINO releases the GIL)."""
    xml, size = patchcore_xml(a)
    pol = PolicyRunner(MODELS / PICK_ID / "exports/openvino" if not a.pick_model else Path(a.pick_model).expanduser(),
                       a.loop_policy_device, a.cams.split(","), TASKS["pick"])
    pc = PatchcoreRunner(xml, a.loop_patchcore_device, size)
    for _ in range(3):
        pol.step(); pc.step()
    lat = {"policy": [], "patchcore": []}
    stop = threading.Event()

    def loop(name, step):
        while not stop.is_set():
            t = time.perf_counter()
            step()
            lat[name].append((time.perf_counter() - t) * 1e3)

    th = [threading.Thread(target=loop, args=("policy", pol.step)), threading.Thread(target=loop, args=("patchcore", pc.step))]
    j0, t0 = rapl.j(), time.perf_counter()
    for t in th:
        t.start()
    time.sleep(a.concurrent_s)
    stop.set()
    for t in th:
        t.join()
    secs, j = time.perf_counter() - t0, rapl.between(j0, rapl.j())
    pol.close()
    row = {"part": "concurrent", "device": f"{a.loop_policy_device}+{a.loop_patchcore_device}", "seconds": round(secs, 1),
           "policy_n": len(lat["policy"]), "policy_p50_ms": pct(lat["policy"], 50), "policy_p99_ms": pct(lat["policy"], 99),
           "patchcore_n": len(lat["patchcore"]), "patchcore_p50_ms": pct(lat["patchcore"], 50),
           "patchcore_p99_ms": pct(lat["patchcore"], 99),
           "watts": None if j is None else round(j / secs, 1),
           "net_watts": None if j is None or idle_w is None else round(j / secs - idle_w, 1), "temp_end_c": temp_c()}
    print(json.dumps(row), flush=True)
    return [row]


def bench_soak(a, rapl, idle_w) -> list[dict]:
    """policy chunk (GPU) + 4 PatchCore views (NPU) back to back; one CSV row per second; one summary per minute."""
    xml, size = patchcore_xml(a)
    pol = PolicyRunner(MODELS / PICK_ID / "exports/openvino" if not a.pick_model else Path(a.pick_model).expanduser(),
                       a.loop_policy_device, a.cams.split(","), TASKS["pick"])
    pc = PatchcoreRunner(xml, a.loop_patchcore_device, size)
    csv_path = ROOT / "runs/bench" / f"soak-{time.strftime('%m%d-%H%M%S')}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    th0, t0, j_start = throttles(), time.perf_counter(), rapl.j()
    minutes, cur, last_s, j_prev = [], {"policy": [], "patchcore": []}, t0, rapl.j()
    with csv_path.open("w") as f:
        f.write("t_s,package_W,temp_C,throttles,policy_ms,patchcore_ms\n")
        while time.perf_counter() - t0 < a.soak:
            t = time.perf_counter(); pol.step(); cur["policy"].append((time.perf_counter() - t) * 1e3)
            for _ in range(4):
                t = time.perf_counter(); pc.step(); cur["patchcore"].append((time.perf_counter() - t) * 1e3)
            now = time.perf_counter()
            if now - last_s >= 1:
                j = rapl.j()
                w = rapl.between(j_prev, j)
                f.write(f"{now - t0:.1f},{'' if w is None else round(w / (now - last_s), 2)},{temp_c() or ''},"
                        f"{throttles() - th0},{cur['policy'][-1]:.1f},{cur['patchcore'][-1]:.1f}\n")
                f.flush()
                j_prev, last_s = j, now
            if len(minutes) < int((now - t0) // 60):
                m = {"minute": len(minutes) + 1, "policy_p50_ms": pct(cur["policy"], 50),
                     "policy_p99_ms": pct(cur["policy"], 99), "patchcore_p50_ms": pct(cur["patchcore"], 50),
                     "patchcore_p99_ms": pct(cur["patchcore"], 99), "temp_c": temp_c(), "throttles": throttles() - th0}
                print(json.dumps(m), flush=True)
                minutes.append(m)
                cur = {"policy": [], "patchcore": []}
    secs, j = time.perf_counter() - t0, rapl.between(j_start, rapl.j())
    pol.close()
    row = {"part": "soak", "device": f"{a.loop_policy_device}+{a.loop_patchcore_device}", "seconds": round(secs), "csv": str(csv_path.relative_to(ROOT)),
           "avg_watts": None if j is None else round(j / secs, 1), "idle_watts": None if idle_w is None else round(idle_w, 1),
           "max_temp_c": max((m["temp_c"] for m in minutes if m["temp_c"] is not None), default=temp_c()),
           "throttles": throttles() - th0, "crit_c": crit_c(), "minutes": minutes}
    if row["max_temp_c"] is not None and row["crit_c"]:
        row["headroom_c"] = round(row["crit_c"] - row["max_temp_c"], 1)
    print(json.dumps({k: v for k, v in row.items() if k != "minutes"}), flush=True)
    return [row]


# ------------------------------------------------------------------------------------------------ report
def fmt(v, unit=""):
    return "–" if v is None else f"{v}{unit}"


def markdown(rows: list[dict], meta: dict) -> str:
    L = [f"# Efficiency results ({meta['time']})", "",
         f"Machine: {meta['cpu']}, OpenVINO {meta['openvino']}, devices {meta['devices']}. "
         f"Idle package power {fmt(meta['idle_w'], ' W')}; mJ below are net of idle. "
         "Made by `src/metrics/bench_models.py`.", ""]
    pol = [r for r in rows if r["part"] == "policy"]
    if pol:
        L += ["## VLA policy, one 50-action chunk (inputs as in the loop: 2 × 1280×720 frames)", "",
              "| Model | Weights | Device | p50 ms | p99 ms | net mJ/chunk | W | Size MB | Load s |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in pol:
            if "error" in r:
                L.append(f"| {r['model']} | {r['variant']} | {r['device']} | error: {r['error'][:60]} | | | | {r['size_mb']} | |")
            else:
                L.append(f"| {r['model']} | {r['variant']} | {r['device']} | {r['p50_ms']} | {r['p99_ms']} | "
                         f"{fmt(r['net_mj_per_inf'])} | {fmt(r['watts'])} | {r['size_mb']} | {r['load_s']} |")
        L += ["", "Before OpenVINO (5 Dec morning, PyTorch on XPU via run_policy.py): ~1000–2000 ms per chunk "
              "(docs/how-we-worked/notes/SORT_PLAN.md).", ""]
    cc = [r for r in rows if r["part"] == "compile"]
    if cc:
        L += ["## Start-up: compile cold vs with the OpenVINO model cache (CACHE_DIR)", "",
              "| Model | Device | IR MB | Cold s | Cached s | Faster |", "|---|---|---|---|---|---|"]
        for r in cc:
            L.append(f"| {r['model']} | {r['device']} | {fmt(r.get('size_mb'))} | " + (f"error: {r['error'][:60]} | | |" if "error" in r
                     else f"{r['cold_s']} | {r['cached_s']} | {r['speedup']}× |"))
        L.append("")
    pc = [r for r in rows if r["part"] == "patchcore"]
    if pc:
        L += ["## PatchCore inspection, one view (1×3×256×256)", "",
              "| Device | p50 ms | p99 ms | net mJ/view | W | Cold compile s |", "|---|---|---|---|---|---|"]
        for r in pc:
            if "error" in r:
                L.append(f"| {r['device']} | error: {r['error'][:60]} | | | | |")
            else:
                L.append(f"| {r['device']} | {r['p50_ms']} | {r['p99_ms']} | {fmt(r['net_mj_per_inf'])} | "
                         f"{fmt(r['watts'])} | {r['compile_s']} |")
        L.append("")
    for r in rows:
        if r["part"] == "concurrent":
            L += [f"## Policy and PatchCore at the same time ({r['device']}, the loop's device split)", "",
                  f"{r['seconds']} s: policy p50 {r['policy_p50_ms']} ms / p99 {r['policy_p99_ms']} ms "
                  f"({r['policy_n']} chunks); PatchCore p50 {r['patchcore_p50_ms']} ms / p99 {r['patchcore_p99_ms']} ms "
                  f"({r['patchcore_n']} views); package {fmt(r['watts'], ' W')} ({fmt(r['net_watts'], ' W')} above idle). "
                  "Compare with the solo rows above.", ""]
        if r["part"] == "soak":
            L += [f"## Thermal soak, {r['seconds']} s of policy chunk + 4 PatchCore views back to back", "",
                  f"Average package {fmt(r['avg_watts'], ' W')} (idle {fmt(r['idle_watts'], ' W')}), "
                  f"max {fmt(r['max_temp_c'], ' °C')} (critical {fmt(r.get('crit_c'), ' °C')}, headroom "
                  f"{fmt(r.get('headroom_c'), ' °C')}), {r['throttles']} throttle events. CSV: `{r['csv']}`.", "",
                  "| Minute | policy p50 | policy p99 | PatchCore p50 | PatchCore p99 | °C | throttles |",
                  "|---|---|---|---|---|---|---|"]
            L += [f"| {m['minute']} | {m['policy_p50_ms']} | {m['policy_p99_ms']} | {m['patchcore_p50_ms']} | "
                  f"{m['patchcore_p99_ms']} | {fmt(m['temp_c'])} | {m['throttles']} |" for m in r["minutes"]]
            L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="policy,patchcore,concurrent", help="policy,patchcore,concurrent,soak")
    ap.add_argument("--pick-model", help="pick export dir (default: Studio model 8a4d0568…/exports/openvino)")
    ap.add_argument("--place-model", help="place export dir (default: Studio model cee317ce…/exports/openvino)")
    ap.add_argument("--int8", action="append", default=[], help="extra policy dir to bench (if Studio put INT8 elsewhere); pick=<dir> / place=<dir> for one policy")
    ap.add_argument("--int8-for", default="pick,place", help="which policy the --int8 dirs belong to")
    ap.add_argument("--cams", default="overhead,wrist")
    ap.add_argument("--patchcore", help="PatchCore model.xml (default: vision.toml)")
    ap.add_argument("--policy-devices", default="CPU,GPU")
    ap.add_argument("--patchcore-devices", default="CPU,GPU,NPU")
    ap.add_argument("--loop-policy-device", default="GPU", help="policy device for concurrent + soak (as the loop)")
    ap.add_argument("--loop-patchcore-device", default="NPU", help="PatchCore device for concurrent + soak")
    ap.add_argument("--compile-devices", default="GPU", help="devices for --only compile (cold vs cached compile)")
    ap.add_argument("--n-policy", type=int, default=30)
    ap.add_argument("--n-patchcore", type=int, default=200)
    ap.add_argument("--idle-s", type=float, default=20)
    ap.add_argument("--cool-s", type=float, default=10, help="pause between runs so heat settles")
    ap.add_argument("--concurrent-s", type=float, default=30)
    ap.add_argument("--soak", type=float, default=600, help="soak seconds")
    ap.add_argument("--md", type=Path, help="also write a markdown table here")
    a = ap.parse_args()
    a.int8_for = a.int8_for.split(",")

    rapl = Rapl()
    if not rapl.ok:
        print("WARNING: RAPL not readable, no energy numbers. Run once per boot:\n"
              "  sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj", flush=True)
    try:
        import openvino as ov
        ov_ver, devs = ov.get_version(), ov.Core().available_devices
    except ImportError:
        ov_ver, devs = None, []
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), platform.processor())
    print(f"{cpu}; OpenVINO {ov_ver}; devices {devs}; measuring idle power for {a.idle_s:.0f} s (keep the laptop idle)", flush=True)
    idle_w = idle_watts(rapl, a.idle_s)
    meta = {"time": time.strftime("%Y-%m-%d %H:%M"), "cpu": cpu, "openvino": ov_ver, "devices": devs,
            "idle_w": None if idle_w is None else round(idle_w, 2), "kernel": platform.release()}

    parts = {"compile": bench_compile, "policy": bench_policies, "patchcore": bench_patchcore, "concurrent": bench_concurrent, "soak": bench_soak}
    rows = []
    for p in a.only.split(","):
        try:
            rows += parts[p](a, rapl, idle_w)
        except Exception as e:  # noqa: BLE001  one failing part shouldn't lose the others
            print(f"{p}: FAILED {type(e).__name__}: {e}", flush=True)
            rows.append({"part": p, "error": f"{type(e).__name__}: {str(e)[:200]}"})

    stamp = time.strftime("%m%d-%H%M%S")
    out = ROOT / "runs/bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"models-{stamp}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    pc = [r for r in rows if r.get("part") == "patchcore" and "p50_ms" in r]
    if pc:   # dashboard device table format (src/dashboard/server.py Live.devices)
        (out / f"bench-{stamp}.json").write_text(json.dumps(pc, indent=1))
    print(f"wrote runs/bench/models-{stamp}.json" + (f" and bench-{stamp}.json" if pc else ""), flush=True)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(markdown([r for r in rows if "part" in r and (r["part"] in ("policy", "patchcore", "compile") or "error" not in r)], meta))
        print(f"wrote {a.md}", flush=True)


if __name__ == "__main__":
    main()
