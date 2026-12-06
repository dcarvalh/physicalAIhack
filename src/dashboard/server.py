"""Live results dashboard for the brick sorter. Standard library only, no internet needed.

    python src/dashboard/server.py            # http://localhost:8765 ; mock data until real runs exist
    python src/dashboard/server.py --mock     # always mock (rehearsal)
    python src/dashboard/server.py --live     # never mock

Reads (all under runs/, all optional, re-read twice a second):
    runs/dashboard/events.jsonl   state / brick / log events from dashboard.emit (the sort loop)
    runs/dashboard/live.jpg       latest camera frame from dashboard.emit.frame
    runs/inspect/decisions.jsonl  PatchCore verdicts + heatmap JPEGs from vision.inspector
    runs/telemetry-*.csv          power / temperature / NPU+iGPU busy from openvino telemetry.py
    runs/bench/bench-*.json       per-device ms and mJ from openvino bench.py
    runs/bench_inspect.json       per-device ms from vision.bench_inspect
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import mimetypes
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from dashboard.emit import STATES  # noqa: E402

RUNS = ROOT / "runs"
DEVICES = ["CPU", "GPU", "NPU"]
# Which engine does each state's heavy lifting (shown as a tag on each state box).
STATE_DEVICE = {"HOMING": "CPU", "ESTOP": "CPU", "PICK": "GPU", "GLIDE": "CPU", "SETTLE": "CPU", "HOME": "CPU", "PRESENT": "GPU", "FREEZE": "CPU", "INSPECT": "NPU",
                "UNROTATE": "CPU", "PLACE": "GPU", "RETURN": "CPU"}
STATE_TEXT = {"HOMING": "Glide back to the start pose", "ESTOP": "Emergency stop, arm frozen", "PICK": "Policy picks a brick", "GLIDE": "Move to inspection pose",
              "SETTLE": "Let the arm settle", "HOME": "Move to start pose", "PRESENT": "Policy picks a brick",
              "FREEZE": "Hold pose", "INSPECT": "Rotate + PatchCore",
              "UNROTATE": "Undo wrist roll", "PLACE": "Policy places on plate",
              "RETURN": "Back home, log brick"}


# Stop/homing states sort_cycle.py also emits; shown as the current state but not as boxes in the loop.
CONTROL_STATES = ("ERROR", "STOP", "DONE", "HOMING", "ESTOP")


def stamp_t(stamp) -> float | None:
    """vision.inspector decision time '20261206-123456-789' (local time) -> epoch seconds."""
    try:
        return time.mktime(time.strptime(stamp[:15], "%Y%m%d-%H%M%S")) + int(stamp[16:19]) / 1000
    except (TypeError, ValueError):
        return None


def jsonl(path: Path, limit: int = 2000) -> list[dict]:
    try:
        lines = path.read_text().splitlines()[-limit:]
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def newest(pattern: str) -> Path | None:
    files = glob.glob(str(RUNS / pattern))
    return Path(max(files, key=lambda f: Path(f).stat().st_mtime)) if files else None


def fnum(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


VIDEOS = ROOT / "docs" / "videos"
TORCH_CHUNK_MS = 1500   # before OpenVINO: PyTorch on XPU via run_policy.py, ~1000-2000 ms per chunk (docs/SORT_PLAN.md; not re-measured)


def newest_bench_with(part: str) -> Path | None:
    """Newest runs/bench/models-*.json that holds a `part` row (the soak is usually its own file)."""
    for f in sorted(glob.glob(str(RUNS / "bench/models-*.json")), key=lambda f: Path(f).stat().st_mtime, reverse=True):
        d = read_json(Path(f))
        if isinstance(d, dict) and any(r.get("part") == part and "error" not in r for r in d.get("rows", [])):
            return Path(f)
    return None


def norm_variant(r: dict) -> dict:
    """'openvino_int8', 'variants/int8' ... -> 'int8'; everything else stays as written (the FP16 export is 'fp16')."""
    v = str(r.get("variant", ""))
    return {**r, "variant": "int8" if "int8" in v.lower() else v}


def efficiency(models_json: Path | None, cycles: Path | None) -> dict:
    """Policy per device (metrics.bench_models) and the share of each sort cycle spent on inference (cycles.jsonl)."""
    out = {"torch_chunk_ms": TORCH_CHUNK_MS}
    doc = read_json(models_json) if models_json else None
    if isinstance(doc, dict):
        rows = doc.get("rows", [])
        soak = newest_bench_with("soak")
        rows = [r for r in rows if r.get("part") != "soak"] + [
            r for r in ((read_json(soak) or {}).get("rows", []) if soak else []) if r.get("part") == "soak"]
        out["policy"] = [{k: norm_variant(r).get(k) for k in ("model", "variant", "device", "p50_ms", "p99_ms", "size_mb")}
                         | {"mj": r.get("net_mj_per_inf") or r.get("mj_per_inf")}
                         for r in rows if r.get("part") == "policy" and "p50_ms" in r]
        for part in ("concurrent", "soak"):
            r = next((r for r in rows if r.get("part") == part and "error" not in r), None)
            if r:
                out[part] = {k: v for k, v in r.items() if k != "minutes"}
    bricks = jsonl(cycles) if cycles else []
    comp = cyc = 0.0
    n = 0
    for b in bricks:
        if not b.get("cycle_s"):
            continue
        ms = sum((b.get(ph) or {}).get("chunks", 0) * ((b.get(ph) or {}).get("policy_ms") or 0) for ph in ("pick", "place"))
        ms += sum(v.get("ms") or 0 for v in (b.get("inspect") or {}).get("views", []))
        comp, cyc, n = comp + ms / 1e3, cyc + b["cycle_s"], n + 1
    if n:
        out["compute"] = {"bricks": n, "compute_s": round(comp / n, 2), "cycle_s": round(cyc / n, 1),
                          "share": round(comp / cyc, 3)}
    return out


def sim_source(mock: bool = False) -> dict:
    """Isaac Sim twin for the picture-in-picture: a live frame, else the newest recorded Isaac video."""
    if not mock and (RUNS / "dashboard/sim.jpg").exists():
        return {"sim_url": "/runs/dashboard/sim.jpg", "sim_kind": "frame"}
    vids = sorted(VIDEOS.glob("isaac*.mp4"), key=lambda p: p.stat().st_mtime)
    if vids:
        return {"sim_url": f"/videos/{vids[-1].name}", "sim_kind": "video"}
    return {"sim_url": "assets/isaac_overhead_mock.jpg", "sim_kind": "placeholder"}


# ----------------------------------------------------------------------------------------- live data
class Live:
    def has_data(self) -> bool:
        return any(p.exists() for p in (RUNS / "dashboard/events.jsonl", RUNS / "inspect/decisions.jsonl"))

    def telemetry(self) -> dict:
        p = newest("telemetry-*.csv")
        if not p:
            return {}
        try:
            allrows = list(csv.DictReader(p.open()))   # 1 row/s; the whole file so J per brick works for every brick
        except OSError:
            return {}
        if not allrows:
            return {}
        rows = allrows[-120:]
        pkg = next((k for k in rows[-1] if k.startswith("package") and k.endswith("_W")), None)
        pkg_j = pkg[:-2] + "_J" if pkg else None
        last = rows[-1]
        return {
            "watts": fnum(last.get(pkg)) if pkg else None,
            "temp_c": fnum(last.get("pkg_C")) or fnum(last.get("hot_C")),
            "npu_pct": fnum(last.get("npu_pct")), "gpu_pct": fnum(last.get("gpu_pct")),
            "gpu_mhz": fnum(last.get("gpu_mhz")),
            # the CSV holds the kernel's since-boot counter: show only what happened during this file
            "throttles": (lambda a, z: None if a is None or z is None else max(0, z - a))(
                fnum(allrows[0].get("throttles")), fnum(last.get("throttles"))),
            "history": [fnum(r.get(pkg)) for r in rows] if pkg else [],
            "temp_history": [fnum(r.get("pkg_C")) for r in rows],
            "_series": [(fnum(r.get("t")), fnum(r.get(pkg_j))) for r in allrows] if pkg_j else [],
            "_path": p,
        }

    def devices(self, decisions: list[dict]) -> dict:
        dev = {d: {} for d in DEVICES}
        p = newest("bench/bench-*.json")
        if p:
            try:
                for r in json.loads(p.read_text()):
                    if r.get("device") in dev and "p50_ms" in r:
                        dev[r["device"]].update(p50_ms=r.get("p50_ms"), p99_ms=r.get("p99_ms"),
                                                mj=r.get("net_mj_per_inf") or r.get("mj_per_inf"),
                                                watts=r.get("watts"), model=Path(r.get("model", "")).parent.name)
            except (OSError, ValueError):
                pass
        bi = RUNS / "bench_inspect.json"
        if bi.exists():
            try:
                for k, r in json.loads(bi.read_text()).items():
                    model, d = k.split("/", 1)
                    if model == "patchcore" and d in dev and r and not dev[d].get("p50_ms"):
                        dev[d].update(p50_ms=r.get("p50_ms"), p99_ms=r.get("p99_ms"), model="patchcore")
            except (OSError, ValueError):
                pass
        active = (decisions[-1].get("device") or {}).get("patchcore") if decisions else None
        return {"table": dev, "active": active}

    def snapshot(self) -> dict:
        events = jsonl(RUNS / "dashboard/events.jsonl", 20000)
        decisions = jsonl(RUNS / "inspect/decisions.jsonl", 2000)
        # Show only the current run: from the newest "sort_cycle started" event on (the logs keep every run).
        t0 = next((e["t"] for e in reversed(events) if e.get("type") == "state"
                   and str(e.get("note", "")).startswith("sort_cycle started")), None)
        if t0 is not None:
            events = [e for e in events if (e.get("t") or 0) >= t0]
            decisions = [d for d in decisions if (stamp_t(d.get("time")) or 0) >= t0 - 1]
        tel = self.telemetry()
        states = [e for e in events if e.get("type") == "state"]
        bricks = [e for e in events if e.get("type") == "brick"]
        cur = states[-1] if states else {}

        # Energy per brick from the telemetry package-energy counter between brick events.
        series = [(t, j) for t, j in tel.pop("_series", []) if t is not None and j is not None]
        tel.pop("_path", None)

        def joules_at(ts):
            prior = [j for t, j in series if t <= ts]
            return prior[-1] if prior else None
        prev_t = states[0]["t"] if states else None
        for b in bricks:
            j0, j1 = (joules_at(prev_t) if prev_t else None), joules_at(b["t"])
            b["energy_j"] = round(j1 - j0, 1) if j0 is not None and j1 is not None and j1 >= j0 else None
            prev_t = b["t"]

        if not bricks and decisions:  # no sort loop events yet: count verdicts instead
            bricks = [{"t": 0, "brick": d.get("brick"), "verdict": d.get("route"), "truth": None} for d in decisions]
        ins = decisions[-1] if decisions else None
        views = []
        if ins and str(ins.get("brick", "")).count("v"):
            pre = str(ins["brick"]).rsplit("v", 1)[0]           # b005v02 -> b005: every view of the current brick
            views = [{"v": str(d.get("brick")), "o": d.get("outcome"), "s": d.get("score")}
                     for d in decisions if str(d.get("brick", "")).rsplit("v", 1)[0] == pre]
            views = list({v["v"]: v for v in views}.values())   # a retried brick: keep the newest score per view
        if ins:
            lat = ins.get("latency_ms") or {}
            ins = {**ins, "image_url": f"/runs/inspect/{ins['image']}" if ins.get("image") else None,
                   "ms": round(sum(v for v in lat.values() if v), 2)}
        live_jpg = RUNS / "dashboard/live.jpg"
        seen = list(dict.fromkeys(e["state"] for e in states if e.get("state") not in CONTROL_STATES))
        order = STATES if set(seen) <= set(STATES) else seen  # SortCycle phases or any other names: show them as seen
        return {
            "source": "live", "states": order, "run_start": t0,
            "state": {"current": cur.get("state"), "since": cur.get("t"), "brick": cur.get("brick"),
                      "note": cur.get("note", ""),
                      "recent": [(s["state"], s["t"]) for s in states[-40:]]},
            "inspection": ins,
            "views": views,
            "scores": [{"s": d.get("score"), "o": d.get("outcome"), "th": d.get("threshold")} for d in decisions[-40:]],
            "defects": [{"brick": d.get("brick"), "score": d.get("score"), "time": d.get("time"),
                         "ms": (d.get("latency_ms") or {}).get("patchcore"), "device": (d.get("device") or {}).get("patchcore"),
                         "image_url": f"/runs/inspect/{d['image']}" if d.get("image") else None}
                        for d in decisions if d.get("outcome") == "bad"][-12:],
            "devices": self.devices(decisions),
            "efficiency": efficiency(newest_bench_with("policy") or newest_bench_with("soak"), newest("sort*/*/cycles.jsonl")),
            "telemetry": tel,
            "bricks": bricks[-200:],
            "log": [e.get("text") for e in events if e.get("type") == "log"][-8:],
            "camera_url": "/runs/dashboard/live.jpg" if live_jpg.exists() else None,
            "camera_stream": "/stream/live.mjpg" if live_jpg.exists() else None,
            "joints": read_json(RUNS / "dashboard/joints.json"),
        }


# ----------------------------------------------------------------------------------------- mock data
class Mock:
    """A believable sort session so the dashboard can be built and rehearsed before the robot works."""
    DUR = {"HOME": 1.6, "PRESENT": 5.5, "FREEZE": 0.6, "INSPECT": 3.2, "UNROTATE": 0.8, "PLACE": 4.6, "RETURN": 2.0}
    BENCH = {"CPU": (41.8, 58.3, 1460.0), "GPU": (6.4, 8.9, 182.0), "NPU": (9.7, 11.2, 74.0)}  # p50, p99, mJ

    def __init__(self):
        self.rng = random.Random(7)
        self.device = "NPU"
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.bricks: list[dict] = []
        self.scores: list[dict] = []
        self.states: list[tuple[str, float]] = []
        self.watts: list[float] = []
        self.temps: list[float] = []
        self.temp = 52.0
        self.log: list[str] = []
        self.heat = {"x": 0.5, "y": 0.5, "r": 0.18}
        now = time.time()
        for i in range(11):  # a session already in progress
            self._finish(i + 1, now - (11 - i) * 18.5)
        self.n = 12
        self._new_brick(now)
        seq = [st for st in STATES for _ in range(max(1, round(self.DUR[st] * 2)))]
        for k in range(120):  # one minute of power history, following the state durations
            self._tick_power(seq[k % len(seq)])

    def _new_brick(self, now):
        r = self.rng
        self.truth = "bad" if r.random() < 0.4 else "good"
        self.retry = r.random() < 0.15
        self.uncertain_first = r.random() < 0.18
        plan = []
        for s in STATES:
            d = self.DUR[s] * r.uniform(0.85, 1.2)
            if s == "PRESENT" and self.retry:
                plan += [("PRESENT", d * 0.8, "missed grasp, retry 1"), ("HOME", 1.2, "retry")]
            if s == "INSPECT" and self.uncertain_first:
                plan += [("INSPECT", d * 0.6, "score in uncertain band: one more view")]
                d *= 0.7
            plan.append((s, d, ""))
        self.plan, self.start, self.idx = plan, now, -1
        self.heat = {"x": r.uniform(0.3, 0.7), "y": r.uniform(0.3, 0.7), "r": r.uniform(0.12, 0.22)}

    def _score(self, truth, uncertain=False):
        r = self.rng
        if uncertain:
            return 0.5 + r.uniform(-0.045, 0.045)
        return min(1.2, max(0.05, r.gauss(0.80, 0.09) if truth == "bad" else r.gauss(0.29, 0.07)))

    def _inspect(self, uncertain=False):
        s = self._score(self.truth, uncertain)
        th, band = 0.5, 0.05
        outcome = "uncertain" if abs(s - th) < band else ("bad" if s >= th else "good")
        if not uncertain and self.rng.random() < 0.04:  # the odd mistake, so accuracy is believable
            outcome = "good" if outcome == "bad" else "bad"
        p50, p99, _ = self.BENCH[self.device]
        ms = round(p50 * self.rng.uniform(0.92, 1.15), 2)
        cls = round(p50 * 0.22 * self.rng.uniform(0.9, 1.1), 2)
        pd = 0.93 if outcome == "bad" else 0.05 if outcome == "good" else 0.55
        pd = min(0.99, max(0.01, pd + self.rng.uniform(-0.04, 0.04)))
        reason = {"bad": f"anomalous and classifier says defect ({pd:.2f})",
                  "good": f"normal and classifier says good ({1 - pd:.2f})",
                  "uncertain": f"anomaly score {s:.3f} within {band} of threshold {th:.3f}"}[outcome]
        self.inspection = {
            "brick": f"brick_{self.n:02d}", "outcome": outcome, "route": "bad" if outcome != "good" else "good",
            "score": round(s, 4), "threshold": th, "uncertain_band": band,
            "probabilities": {"good": round(1 - pd, 3), "defect": round(pd, 3)},
            "reason": reason, "latency_ms": {"patchcore": ms, "classifier": cls},
            "device": {"patchcore": self.device, "classifier": self.device},
            "ms": round(ms + cls, 2), "heat": {**self.heat, "k": max(0.05, min(1.0, (s - 0.15) / 0.75))},
            "image_url": None, "time": time.strftime("%H:%M:%S"),
        }
        if outcome == "bad":
            self.defects = (getattr(self, "defects", []) + [{"brick": self.inspection["brick"], "score": round(s, 4),
                            "time": self.inspection["time"], "ms": ms, "device": self.device,
                            "heat": self.inspection["heat"], "image_url": None}])[-12:]
        self.scores.append({"s": round(s, 4), "o": outcome, "th": th})
        self.scores = self.scores[-40:]
        return outcome

    def _finish(self, n, t):
        r = self.rng
        truth = "bad" if r.random() < 0.4 else "good"
        self.truth, self.n = truth, n
        reins = r.random() < 0.15
        if reins:
            self._inspect(uncertain=True)
        out = self._inspect()
        verdict = "bad" if out != "good" else "good"
        cyc = round(sum(self.DUR.values()) * r.uniform(0.95, 1.25) + (2.5 if reins else 0), 1)
        self.bricks.append({"t": t, "brick": n, "verdict": verdict, "plate": "green" if verdict == "good" else "blue",
                            "truth": truth, "cycle_s": cyc, "retries": int(r.random() < 0.12),
                            "reinspections": int(reins), "policy_ms": round(r.uniform(88, 118), 1),
                            "energy_j": round(cyc * r.uniform(13.5, 16.5), 1)})

    def _tick_power(self, st):
        r = self.rng
        base = 6.5 + (9.0 if STATE_DEVICE.get(st) == "GPU" else 0)
        if st == "INSPECT":
            base += {"CPU": 14.0, "GPU": 6.0, "NPU": 1.8}[self.device]
        w = base + r.gauss(0, 0.6)
        self.temp += (40 + w * 1.6 - self.temp) * 0.05 + r.gauss(0, 0.15)
        self.watts = (self.watts + [round(w, 2)])[-120:]
        self.temps = (self.temps + [round(self.temp, 1)])[-120:]
        return w

    def set_device(self, d):
        with self.lock:
            if d in DEVICES:
                self.device = d
                self.log.append(f"{time.strftime('%H:%M:%S')}  PatchCore moved to {d} (recompiled from cache)")

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            el, idx = now - self.start, 0
            acc = 0.0
            for idx, (_, d, _) in enumerate(self.plan):
                if el < acc + d:
                    break
                acc += d
            else:
                v = self.inspection["route"] if self.inspection else "good"
                self.bricks.append({"t": now, "brick": self.n, "verdict": v, "plate": "green" if v == "good" else "blue",
                                    "truth": self.truth if self.rng.random() > 0.03 else ("good" if v == "bad" else "bad"),
                                    "cycle_s": round(el, 1), "retries": int(self.retry),
                                    "reinspections": int(self.uncertain_first),
                                    "policy_ms": round(self.rng.uniform(88, 118), 1),
                                    "energy_j": round(sum(self.watts[-int(el * 2):]) / 2, 1)})
                self.log.append(f"{time.strftime('%H:%M:%S')}  brick {self.n:02d} -> {v} plate "
                                f"({'green' if v == 'good' else 'blue'}), {el:.1f} s")
                self.n += 1
                self._new_brick(now)
                self.idx = 0
                self.states.append((self.plan[0][0], now))
                self._tick_power(self.plan[0][0])
                return self._snap(now)
            if idx != self.idx:
                st, _, note = self.plan[idx]
                self.idx = idx
                self.states.append((st, self.start + acc))
                if note:
                    self.log.append(f"{time.strftime('%H:%M:%S')}  {st}: {note}")
                if st == "INSPECT":
                    self._inspect(uncertain=bool(note))
            if now - getattr(self, "_last_tick", 0) >= 0.5:  # 2 Hz, however many browsers are open
                self._last_tick = now
                self._tick_power(self.plan[self.idx][0])
            return self._snap(now)

    def _snap(self, now):
        st, d, note = self.plan[max(self.idx, 0)]
        acc = sum(x[1] for x in self.plan[:max(self.idx, 0)])
        table = {k: {"p50_ms": v[0], "p99_ms": v[1], "mj": v[2], "model": "patchcore"} for k, v in self.BENCH.items()}
        npu = 88.0 if st == "INSPECT" and self.device == "NPU" else self.rng.uniform(0, 3)
        gpu = (72.0 if STATE_DEVICE[st] == "GPU" else 4.0) + (40 if st == "INSPECT" and self.device == "GPU" else 0)
        return {
            "source": "mock",
            "state": {"current": st, "since": self.start + acc, "duration": d, "brick": self.n, "note": note,
                      "recent": self.states[-40:]},
            "inspection": self.inspection,
            "scores": self.scores,
            "defects": getattr(self, "defects", []),
            "devices": {"table": table, "active": self.device, "switchable": True},
            "efficiency": {"torch_chunk_ms": TORCH_CHUNK_MS,
                           "policy": [{"model": "smolvla_pick", "variant": v, "device": d, "p50_ms": a, "p99_ms": b,
                                       "mj": e} for v, d, a, b, e in (("fp16", "CPU", 690.0, 742.0, 9800.0),
                                                                      ("fp16", "GPU", 64.0, 81.0, 880.0),
                                                                      ("int8", "GPU", 49.0, 63.0, 640.0))],
                           "concurrent": {"policy_p50_ms": 66.0, "patchcore_p50_ms": 31.0},
                           "soak": {"seconds": 600, "max_temp_c": 71.0, "headroom_c": 29.0, "throttles": 0},
                           "compute": {"bricks": 3, "compute_s": 5.1, "cycle_s": 62.0, "share": 0.082}},
            "telemetry": {"watts": self.watts[-1], "temp_c": self.temps[-1], "npu_pct": round(npu, 1),
                          "gpu_pct": round(min(99, gpu + self.rng.uniform(-3, 3)), 1), "gpu_mhz": 2050.0,
                          "throttles": 0, "history": self.watts, "temp_history": self.temps},
            "bricks": self.bricks[-200:],
            "log": self.log[-8:],
            "camera_url": "assets/camera_mock.jpg",
        }


# ----------------------------------------------------------------------------------------- server
def run_summary(path: Path) -> dict | None:
    """One sort run (runs/sort/<time>/cycles.jsonl): cycle, phase times, inference share, arm wait per chunk."""
    rows = [b for b in jsonl(path) if b.get("cycle_s")]
    if not rows:
        return None
    def ph(b, k):
        return b.get(k) or {}
    comp = sum(ph(b, p).get("chunks", 0) * (ph(b, p).get("policy_ms") or 0) for b in rows for p in ("pick", "place"))
    comp += sum(v.get("ms") or 0 for b in rows for v in ph(b, "inspect").get("views", []))
    cyc = sum(b["cycle_s"] for b in rows)
    stalls = [ph(b, p)["stall_ms"] for b in rows for p in ("pick", "place") if ph(b, p).get("stall_ms") is not None]
    leads = {ph(b, p).get("async_lead", 0) or 0 for b in rows for p in ("pick", "place")}
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None   # noqa: E731
    return {"run": (path.parent.parent.name.replace("sort_", "") + " " if path.parent.parent.name != "sort" else "")
            + path.parent.name, "bricks": len(rows), "cycle_s": round(cyc / len(rows), 1),
            "pick_s": mean([ph(b, "pick").get("s") for b in rows if ph(b, "pick").get("s")]),
            "place_s": mean([ph(b, "place").get("s") for b in rows if ph(b, "place").get("s")]),
            "policy_ms": mean([ph(b, p)["policy_ms"] for b in rows for p in ("pick", "place") if ph(b, p).get("policy_ms")]),
            "inspect_ms": mean([v["ms"] for b in rows for v in ph(b, "inspect").get("views", []) if v.get("ms")]),
            "compute_s": round(comp / 1e3 / len(rows), 2), "share": round(comp / 1e3 / cyc, 3),
            "stall_ms": mean(stalls), "async": max(leads) > 0,
            "late_ticks": sum(ph(b, p).get("late_ticks") or 0 for b in rows for p in ("pick", "place"))}


def efficiency_page(live: "Live") -> dict:
    """Everything the /efficiency page shows, from runs/bench/models-*.json, runs/sort/*/cycles.jsonl, telemetry."""
    out = {"source": "live", "torch_chunk_ms": TORCH_CHUNK_MS}
    p = newest_bench_with("policy") or newest_bench_with("patchcore")
    doc = read_json(p) if p else None
    if isinstance(doc, dict):
        rows = doc.get("rows", [])
        out["meta"] = doc.get("meta", {})
        out["policy"] = [norm_variant(r) for r in rows if r.get("part") == "policy"]
        out["patchcore"] = [r for r in rows if r.get("part") == "patchcore"]
        out["concurrent"] = next((r for r in rows if r.get("part") == "concurrent" and "error" not in r), None)
    soaks = sorted(glob.glob(str(RUNS / "bench/models-*.json")), key=lambda f: Path(f).stat().st_mtime)
    for f in reversed(soaks):   # the soak is usually its own run: newest file that has one
        d = read_json(Path(f))
        r = next((r for r in (d or {}).get("rows", []) if r.get("part") == "soak" and "error" not in r), None)
        if r:
            out["soak"] = r
            break
    comp: dict = {}   # compile rows from every bench file, newest row per (model, device): pi05 and smolvla ran separately
    for f in reversed(soaks):
        for r in (read_json(Path(f)) or {}).get("rows", []):
            if r.get("part") == "compile" and "error" not in r:
                comp.setdefault((r.get("model"), r.get("device")), r)
    out["compile"] = list(comp.values())
    runs = [run_summary(Path(f)) for f in sorted(glob.glob(str(RUNS / "sort*/*/cycles.jsonl")),
                                                  key=lambda f: Path(f).stat().st_mtime)]
    out["runs"] = [r for r in runs if r][-8:]
    snap = live.snapshot() if live.has_data() else {}
    ej = [b["energy_j"] for b in snap.get("bricks", []) if b.get("energy_j")]
    tel = snap.get("telemetry") or {}
    last = out["runs"][-1] if out["runs"] else None
    jb = round(sum(ej) / len(ej), 1) if ej else None
    if jb is None:   # no live run: newest collect_run.sh SUMMARY.json (runs/ or docs/efficiency_*/runs/)
        sums = sorted(glob.glob(str(RUNS / "sort*/*/SUMMARY.json")) + glob.glob(str(ROOT / "docs/efficiency_*/runs/*/SUMMARY.json")),
                      key=lambda f: Path(f).stat().st_mtime)
        for f in reversed(sums):
            v = (read_json(Path(f)) or {}).get("j_per_brick_run_avg")
            if v:
                jb = float(v)
                break
    out["product"] = {
        "j_per_brick": jb,
        "bricks_per_hour": round(3600 / last["cycle_s"]) if last else None,
        "wh_per_1000": round(jb * 1000 / 3600, 1) if jb else None,
        "watts_now": tel.get("watts"), "temp_now": tel.get("temp_c"),
    }
    if not (doc or out["runs"] or "soak" in out):
        return {**MOCK_EFFICIENCY, "source": "mock"}
    return out


MOCK_EFFICIENCY = {   # rehearsal numbers, shown with a MOCK badge until real files exist
    "torch_chunk_ms": TORCH_CHUNK_MS,
    "meta": {"cpu": "Intel Core Ultra (Series 3)", "openvino": "mock", "idle_w": 3.3},
    "policy": [{"model": m, "variant": v, "device": d, "p50_ms": a, "p99_ms": b, "net_mj_per_inf": e, "size_mb": z}
               for m in ("smolvla_pick", "smolvla_place")
               for v, d, a, b, e, z in (("fp16", "CPU", 690.0, 742.0, 9800.0, 900.0), ("fp16", "GPU", 64.0, 81.0, 880.0, 900.0),
                                        ("int8", "CPU", 520.0, 560.0, 7600.0, 460.0), ("int8", "GPU", 49.0, 63.0, 640.0, 460.0))],
    "patchcore": [{"device": d, "p50_ms": a, "p99_ms": b, "net_mj_per_inf": e, "compile_s": c}
                  for d, a, b, e, c in (("CPU", 41.8, 58.3, 1460.0, 1.2), ("GPU", 6.4, 8.9, 182.0, 3.1), ("NPU", 9.7, 11.2, 74.0, 2.4))],
    "compile": [{"model": "smolvla_pick", "device": "GPU", "cold_s": 7.3, "cached_s": 0.27, "speedup": 27.0}],
    "concurrent": {"device": "GPU+NPU", "policy_p50_ms": 66.0, "policy_p99_ms": 84.0, "patchcore_p50_ms": 10.4,
                   "patchcore_p99_ms": 12.9, "watts": 21.4, "net_watts": 18.1},
    "soak": {"seconds": 600, "avg_watts": 19.8, "idle_watts": 3.3, "max_temp_c": 71.0, "crit_c": 100.0, "headroom_c": 29.0,
             "throttles": 0, "minutes": [{"minute": i + 1, "policy_p50_ms": 64 + i * 0.3, "policy_p99_ms": 80 + i * 0.4,
                                          "patchcore_p50_ms": 9.7, "patchcore_p99_ms": 11.3, "temp_c": 58 + i * 1.3,
                                          "throttles": 0} for i in range(10)]},
    "runs": [{"run": "sync", "bricks": 3, "cycle_s": 62.0, "pick_s": 14.2, "place_s": 11.6, "policy_ms": 106.0,
              "inspect_ms": 62.0, "compute_s": 3.9, "share": 0.063, "stall_ms": 105.0, "async": False, "late_ticks": 0},
             {"run": "async", "bricks": 3, "cycle_s": 60.8, "pick_s": 13.6, "place_s": 11.1, "policy_ms": 108.0,
              "inspect_ms": 31.0, "compute_s": 3.8, "share": 0.062, "stall_ms": 0.4, "async": True, "late_ticks": 1}],
    "product": {"j_per_brick": 1180.0, "bricks_per_hour": 58, "wh_per_1000": 327.8, "watts_now": 18.9, "temp_now": 63.0},
}


class App:
    def __init__(self, mode: str):
        self.mode, self.live, self._mock = mode, Live(), None

    @property
    def mock(self) -> Mock:
        if self._mock is None:
            self._mock = Mock()
        return self._mock

    def efficiency(self) -> dict:
        if self.mode == "mock":
            return {**MOCK_EFFICIENCY, "source": "mock"}
        return efficiency_page(self.live)

    def snapshot(self) -> dict:
        use_mock = self.mode == "mock" or (self.mode == "auto" and not self.live.has_data())
        snap = self.mock.snapshot() if use_mock else self.live.snapshot()
        snap.setdefault("states", STATES)
        snap.update(now=time.time(), started=APP_START,
                    state_device={**STATE_DEVICE, **{k: STATE_DEVICE.get(k, "CPU") for k in snap["states"]}},
                    state_text={**STATE_TEXT, **{k: STATE_TEXT.get(k, "") for k in snap["states"]}})
        return snap


APP_START = time.time()


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _file(self, p: Path):
            try:
                self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            except OSError:
                self._send(404, b"not found", "text/plain")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._file(HERE / "index.html")
            if u.path in ("/efficiency", "/efficiency.html"):
                return self._file(HERE / "efficiency.html")
            if u.path == "/api/efficiency":
                return self._send(200, json.dumps(app.efficiency()).encode(), "application/json")
            if u.path == "/api/state":
                return self._send(200, json.dumps(app.snapshot()).encode(), "application/json")
            if u.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        self.wfile.write(f"data: {json.dumps(app.snapshot())}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.5)
                except (BrokenPipeError, ConnectionResetError):
                    return
            if u.path == "/stream/live.mjpg":  # push each new live.jpg as soon as it lands (no polling lag)
                src = RUNS / "dashboard/live.jpg"
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last, sent = None, 0.0
                try:
                    while True:
                        try:
                            m = src.stat().st_mtime_ns
                        except OSError:
                            m = None
                        if m and (m != last or time.time() - sent > 2):   # resend every 2 s: notices closed tabs
                            sent = time.time()
                            try:
                                jpg = src.read_bytes()
                            except OSError:
                                jpg = b""
                            if jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9":  # skip half-written files
                                last = m
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                                self.wfile.flush()
                        time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError):
                    return
            if u.path.startswith("/assets/"):
                p = (HERE / u.path.lstrip("/")).resolve()
                return self._file(p) if p.is_relative_to(HERE / "assets") else self._send(404, b"not found", "text/plain")
            if u.path.startswith("/videos/"):  # Isaac Sim recordings checked in under docs/videos
                p = (VIDEOS / u.path[len("/videos/"):]).resolve()
                ok = p.suffix.lower() in (".mp4", ".webm") and p.is_relative_to(VIDEOS)
                return self._file(p) if ok else self._send(404, b"not found", "text/plain")
            if u.path.startswith("/runs/"):  # only images under runs/dashboard and runs/inspect
                p = (ROOT / u.path.lstrip("/")).resolve()
                ok = p.suffix.lower() in (".jpg", ".jpeg", ".png") and any(
                    p.is_relative_to(RUNS / d) for d in ("dashboard", "inspect"))
                return self._file(p) if ok else self._send(404, b"not found", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/device":  # mock only: the live inspector picks its own device
                d = parse_qs(u.query).get("d", [""])[0].upper()
                if app._mock is not None:
                    app.mock.set_device(d)
                return self._send(200, b"{}", "application/json")
            self._send(404, b"not found", "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mock", action="store_const", dest="mode", const="mock")
    g.add_argument("--live", action="store_const", dest="mode", const="live")
    ap.set_defaults(mode="auto")
    a = ap.parse_args()
    app = App(a.mode)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    srv.daemon_threads = True
    srv.allow_reuse_address = True

    def reload_on_change():   # after a `git pull`, restart with the new code (no stale dashboard on demo day)
        files = [Path(__file__), HERE / "index.html", HERE / "efficiency.html"]
        stamp = lambda: [f.stat().st_mtime if f.exists() else 0 for f in files]
        first = stamp()
        while True:
            time.sleep(3)
            if stamp() != first:
                print("dashboard code changed: restarting", flush=True)
                srv.server_close()
                os.execv(sys.executable, [sys.executable] + sys.argv)
    threading.Thread(target=reload_on_change, daemon=True).start()
    print(f"dashboard ({a.mode}) on http://localhost:{a.port}  (reading {RUNS})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
