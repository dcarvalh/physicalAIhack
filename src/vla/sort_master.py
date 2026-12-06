"""Master control loop: check everything, then run the sort cycle (src/vla/sort_cycle.py, Mike) on the arm.

  python3 src/vla/sort_master.py                       # DRY RUN (default): all checks + sort_cycle --dry-run, nothing moves
  python3 src/vla/sort_master.py --real --hand-pick    # real: brick handed in at the inspect pose (no pick model)
  python3 src/vla/sort_master.py --real --bricks 3     # real: SmolVLA pick + PatchCore + SmolVLA place, 3 bricks

It re-runs itself with Studio's venv Python (physicalai, lerobot, openvino). Run it from the main checkout
(~/physicalAIhack): models/ and data/ are not in git. A failed check stops it before anything is opened.
--real also locks the cameras (src/vla/lock_cameras.sh) and waits for you to type "go" before the arm moves.
Stop: Ctrl+C once or `touch src/vla/STOP`: the brick drops where the arm is, the arm glides home (poses.json "home").
E-STOP: Ctrl+C twice or `touch src/vla/ESTOP`: the arm freezes where it is (torque on). Ctrl+C 3x quits at once.
Everything after `--` goes to sort_cycle.py unchanged, e.g. `-- --place-timeout 30`.
--real also starts the live dashboard (src/dashboard/server.py --live, low priority, keeps running after the run so
the results stay on screen) unless it is already up or --no-dashboard is given, and opens it in the browser.
--real also logs power, temperature and NPU/iGPU busy at 1 Hz (src/metrics/telemetry.py -> runs/telemetry-*.csv,
stopped when the run ends) so the dashboard shows W, degrees C and J per brick; --no-telemetry turns it off.
"""

from __future__ import annotations

import argparse
import glob
import shutil
import time
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STUDIO_PY = Path.home() / "physical-ai-studio/application/backend/.venv/bin/python"
if Path(sys.executable).resolve() != STUDIO_PY.resolve() and STUDIO_PY.exists():
    os.execv(str(STUDIO_PY), [str(STUDIO_PY), "-I", __file__, *sys.argv[1:]])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

MODELS = Path.home() / ".local/share/physicalai/models"
PLACE_ID = "cee317ce-d36e-421a-84d5-c0b5e4ab2abb"   # smolvla_place_2cam_v1 (green + blue by task text)
PICK_ID = "8a4d0568-99a6-4d08-97e7-2f7dbe269040"    # smolvla_pick_2cam_v1 ("pick up a brick")
FOLLOWER_SERIAL = "5B8E115559"
SIDE_D415 = "243722061698"
# The box PatchCore was trained on (vision.prepare --box 470 75 440 440, 5 Dec): it reproduces the training
# crops exactly; [420, 30] differs by ~29 grey levels per pixel.
TRAINED_CROP = [470, 75, 440, 440]
DASHBOARD = "http://localhost:8765"

results: list[tuple[str, str, str]] = []   # (status, check, detail)


def check(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"  [{status:4}] {name}" + (f": {detail}" if detail else ""), flush=True)


def holders(dev: str) -> list[str]:
    """Processes with `dev` open, as 'pid cmd'."""
    real, out = os.path.realpath(dev), []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if any(os.path.realpath(f"/proc/{pid}/fd/{fd}") == real for fd in os.listdir(f"/proc/{pid}/fd")):
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
                out.append(f"{pid} {cmd[:70]}")
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            pass
    return out


def run_checks(a) -> None:
    print("\n== software", flush=True)
    check("OK" if Path(sys.executable).resolve() == STUDIO_PY.resolve() else "FAIL", "Python",
          str(sys.executable))
    if ".claude/worktrees" in str(ROOT):
        check("WARN", "checkout", f"{ROOT} is a worktree; models/ and data/ live in the main checkout")
    exports = [("place model", PLACE_ID)] + ([] if a.hand_pick else [("pick model", PICK_ID)])
    for name, mid in exports:
        p = MODELS / mid / "exports/openvino"
        ok = (p / "smolvla.xml").exists() and (p / "manifest.json").exists()
        check("OK" if ok else "FAIL", name, str(p) if ok else f"missing {p}")
    if a.hand_pick:
        check("OK", "pick", "by hand (--hand-pick): arm waits open at the inspect pose, Enter = go")

    from vision import config as vconfig
    vcfg = vconfig.load()
    pc = vconfig.path(vcfg["models"]["patchcore"])
    if (pc / "model.xml").exists():
        md = json.loads((pc / "metadata.json").read_text()) if (pc / "metadata.json").exists() else {}
        kind = vcfg["decision"].get("score", "image")
        thr = (md.get("brick_threshold", vcfg["decision"].get("brick_threshold", "?")) if kind == "brick"
               else md.get("threshold", "?"))
        check("OK", "PatchCore", f"{pc} on {vcfg['models']['device']}, {kind} score, per-view threshold {thr}")
    else:
        check("FAIL", "PatchCore", f"no {pc}/model.xml (run from the main checkout, or train it)")
    cls = vcfg["models"].get("classifier") or ""
    on = bool(cls) and (vconfig.path(cls) / "classifier.json").exists()
    check("OK", "classifier", f"ON ({cls})" if on else "off: PatchCore only")

    crop = json.loads((HERE / "poses.json").read_text())["inspection_crop_xywh_1280x720"]
    check("OK" if crop == TRAINED_CROP else "FAIL", "inspection crop",
          f"poses.json {crop}" + ("" if crop == TRAINED_CROP else f", PatchCore was trained on {TRAINED_CROP}"))

    print("\n== hardware (read only: nothing is opened for streaming or moved)", flush=True)
    ports = glob.glob(f"/dev/serial/by-id/*{FOLLOWER_SERIAL}*")
    if not ports:
        check("FAIL", "follower arm", f"USB serial {FOLLOWER_SERIAL} not connected")
    else:
        h = holders(ports[0])
        check("FAIL" if h else "OK", "follower arm",
              f"{os.path.realpath(ports[0])} " + (f"HELD BY {h} (close the Studio session)" if h else "free"))
    from run_policy import OVERHEAD_USB_SERIAL, WRIST_USB_SERIAL, find_color_node
    for name, serial in (("overhead camera", OVERHEAD_USB_SERIAL), ("wrist camera", WRIST_USB_SERIAL)):
        try:
            node = find_color_node(serial, name)
        except SystemExit as e:
            check("FAIL", name, str(e))
            continue
        h = holders(node)
        check("FAIL" if h else "OK", name, f"{node} " + (f"HELD BY {h}" if h else "free"))
    try:
        import pyrealsense2 as rs
        serials = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        check("OK" if SIDE_D415 in serials else "FAIL", "side D415 (inspection)",
              "connected" if SIDE_D415 in serials else f"{SIDE_D415} not found (found {serials})")
    except Exception as e:  # noqa: BLE001
        check("FAIL", "side D415 (inspection)", f"librealsense: {e}")

    print("\n== run", flush=True)
    stop = HERE / "STOP"
    if (HERE / "ESTOP").exists():
        check("WARN", "ESTOP file", "exists (sort_cycle removes it at start)")
    check("WARN" if stop.exists() else "OK", "STOP file", "exists (sort_cycle removes it at start)" if stop.exists()
          else "none")
    rapl = glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj")
    readable = bool(rapl) and all(os.access(p, os.R_OK) for p in rapl)
    check("OK" if readable else "WARN", "power counters",
          "RAPL readable: --real logs W, temperature and J per brick" if readable else
          "RAPL not readable: no power or J per brick. Once per boot: "
          "sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj")
    if dashboard_up():
        check("OK", "dashboard", f"{DASHBOARD} is up")
    elif a.no_dashboard:
        check("WARN", "dashboard", "not running and --no-dashboard: no live view")
    else:
        check("OK", "dashboard", f"not running yet; --real starts it at {DASHBOARD}")


def dashboard_up() -> bool:
    try:
        urllib.request.urlopen(DASHBOARD, timeout=1)
        return True
    except Exception:  # noqa: BLE001
        return False


def start_dashboard() -> None:
    """Live dashboard in its own process at nice 10, so the arm loop wins any CPU contention. Left running."""
    if dashboard_up():
        print(f"dashboard: already up at {DASHBOARD}", flush=True)
        return
    log = ROOT / "runs" / "dashboard" / "server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([sys.executable, "-I", str(HERE.parent / "dashboard" / "server.py"), "--live"],
                         cwd=ROOT, stdout=log.open("a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, preexec_fn=lambda: os.nice(10))
    for _ in range(20):
        if dashboard_up():
            break
        time.sleep(0.2)
    else:
        print(f"dashboard: did not come up (see {log}); running without it", flush=True)
        return
    print(f"dashboard: started at {DASHBOARD} (pid {p.pid}, log {log}; stop it with `kill {p.pid}`)", flush=True)
    if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", DASHBOARD], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)


def start_telemetry() -> subprocess.Popen | None:
    """1 Hz power/temperature CSV (src/metrics/telemetry.py) in its own low-priority process; reads sysfs only."""
    out = ROOT / "runs" / f"telemetry-{time.strftime('%m%d-%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.Popen([sys.executable, "-I", str(HERE.parent / "metrics" / "telemetry.py"), "--out", str(out)],
                             cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             preexec_fn=lambda: os.nice(10))
    except OSError as e:
        print(f"telemetry: could not start ({e}); running without it", flush=True)
        return None
    print(f"telemetry: logging power and temperature to {out} (pid {p.pid})", flush=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="really run the arm (default: dry run, nothing moves)")
    ap.add_argument("--hand-pick", action="store_true", help="no pick model: hand the brick in")
    ap.add_argument("--bricks", type=int, default=1, help="bricks to sort (0 = until Ctrl+C / STOP); default 1")
    ap.add_argument("--views", type=int, default=4, help="wrist angles to inspect (sort_cycle default 4)")
    ap.add_argument("--device", default="GPU", help="OpenVINO device for both policies (GPU = iGPU)")
    ap.add_argument("--no-dashboard", action="store_true", help="don't start the live dashboard server")
    ap.add_argument("--no-telemetry", action="store_true", help="don't log power/temperature (src/metrics/telemetry.py)")
    ap.add_argument("--voice", action="store_true", help="spoken feedback (src/voice/narrator.py, own process)")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)

    print(f"sort master: {'REAL RUN' if a.real else 'DRY RUN (nothing moves)'} from {ROOT}", flush=True)
    run_checks(a)
    fails = [r for r in results if r[0] == "FAIL"]

    cmd = [sys.executable, "-I", str(HERE / "sort_cycle.py"), "--place-model", str(MODELS / PLACE_ID / "exports/openvino"),
           "--bricks", str(a.bricks), "--views", str(a.views), "--policy-device", a.device]
    cmd += ["--hand-pick"] if a.hand_pick else ["--pick-model", str(MODELS / PICK_ID / "exports/openvino")]
    cmd += extra
    env = {**os.environ, "PYTHONPATH": str(HERE.parent)}

    print("\n== sort_cycle settings (its own dry run)", flush=True)
    subprocess.call([*cmd, "--dry-run"], cwd=ROOT, env=env)

    print(f"\n{len(results) - len(fails)} of {len(results)} checks OK or WARN, {len(fails)} FAILED.", flush=True)
    if fails:
        sys.exit("Not running: fix the FAILED checks above first.")
    if not a.real:
        print("Dry run done. Nothing was opened or moved. Real run: add --real.", flush=True)
        return

    print("\n== locking cameras (src/vla/lock_cameras.sh)", flush=True)
    subprocess.call(["bash", str(HERE / "lock_cameras.sh")])
    if not a.no_dashboard:
        start_dashboard()
    plan = "hand-fed brick" if a.hand_pick else "SmolVLA pick"
    print(f"\nTHE ARM WILL MOVE: {a.bricks or 'unlimited'} brick(s), {plan} -> {a.views}-view PatchCore -> "
          "SmolVLA place (green = good, blue = defect).\nStop + go home: Ctrl+C or `touch src/vla/STOP`. "
          "Freeze now: Ctrl+C twice or `touch src/vla/ESTOP`.", flush=True)
    if input('Type "go" to start: ').strip().lower() != "go":
        sys.exit("Not started.")
    tele = None if a.no_telemetry else start_telemetry()
    voice = None
    if a.voice:   # reads runs/dashboard/events.jsonl only; it can't slow or stop the arm
        voice = subprocess.Popen([sys.executable, str(ROOT / "src/voice/narrator.py")]
                                 + (["--hand-pick"] if a.hand_pick else []), cwd=ROOT)
    try:
        # Not subprocess.call: on Ctrl+C it kills the loop after 0.25 s, before the arm has glided home. The loop
        # gets the same Ctrl+C from the terminal and handles it (once = home, twice = freeze, 3x = quit); wait for it.
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
        while True:
            try:
                rc = proc.wait()
                break
            except KeyboardInterrupt:
                continue
    finally:
        if voice:
            time.sleep(4)   # let it say "Stopping" / "Batch complete"
            voice.terminate()
        if tele:
            tele.terminate()
    sys.exit(rc)


if __name__ == "__main__":
    main()
