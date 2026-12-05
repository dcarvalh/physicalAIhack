"""Run a Studio model on the arm via the runtime websocket, then hold the session open (arm keeps torque)
until the file STOP_FILE exists. Usage: [MODEL=<studio model id>] studio_run_model.py "<task>" [run_seconds]
Default model = SmolVLA place cee317ce; SmolVLA pick = 8a4d0568-99a6-4d08-97e7-2f7dbe269040 (task "pick up a brick")."""
import asyncio, json, os, sys, time, uuid
import urllib.request
import websockets

PROJECT = "a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b"
ENV_ID = "f04e7e6c-37e5-4bce-a8a0-e959134be098"
MODEL = os.environ.get("MODEL", "cee317ce-d36e-421a-84d5-c0b5e4ab2abb")
TASK = sys.argv[1]
RUN_S = float(sys.argv[2]) if len(sys.argv) > 2 else 15
STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")
GO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GO")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


FOLLOWER_SERIAL, LEADER_SERIAL = "5B8E115559", "5C93149332"
APP_LOG = os.path.expanduser("~/.local/share/physicalai/logs/app.log")


def preflight():
    """SAFETY 1: force Studio to rescan serial ports (its cache goes stale after a replug) and check it
    agrees with /dev/serial/by-id."""
    real = {}
    for p in os.listdir("/dev/serial/by-id"):
        for s in (FOLLOWER_SERIAL, LEADER_SERIAL):
            if s in p:
                real[s] = os.path.realpath(os.path.join("/dev/serial/by-id", p))
    found = json.load(urllib.request.urlopen(
        "http://localhost:7860/api/robots/catalog/SO101_Follower/discover"))
    studio = {d["serial_number"]: d["connection_string"] for d in found}
    log("by-id:", real, "studio:", studio)
    for s, port in real.items():
        if studio.get(s) != port:
            raise SystemExit(f"ABORT: Studio maps {s} to {studio.get(s)}, real port {port}")
    if FOLLOWER_SERIAL not in real:
        raise SystemExit("ABORT: follower not connected")


def by_id_port(serial: str) -> str:
    p = next(p for p in os.listdir("/dev/serial/by-id") if serial in p)
    return os.path.realpath(os.path.join("/dev/serial/by-id", p))


def port_holders(dev: str) -> set:
    pids = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.path.realpath(f"/proc/{pid}/fd/{fd}") == dev:
                    pids.add(int(pid))
        except (PermissionError, FileNotFoundError):
            pass
    return pids


def studio_main_pid() -> int:
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if cmd[0].endswith(b"/python") and any(c.endswith(b"/physicalai-studio") for c in cmd) and b"serve" in cmd:
            return int(pid)
    raise SystemExit("ABORT: Studio backend not found")


def connected_roles(since: float) -> dict:
    roles = {}
    for line in open(APP_LOG, errors="ignore").readlines()[-3000:]:
        if "SO-101 connected on" not in line:
            continue
        try:
            rec = json.loads(line)["record"]
        except Exception:
            continue
        if rec["time"]["timestamp"] < since - 1:
            continue
        msg = rec["message"]
        role = msg.split("role=")[1].split(",")[0] if "role=" in msg else "?"
        for s in (FOLLOWER_SERIAL, LEADER_SERIAL):
            if s in msg:
                roles[s] = role
    return roles


async def main():
    preflight()
    envs = json.load(urllib.request.urlopen(f"http://localhost:7860/api/projects/{PROJECT}/environments"))
    env = next(e for e in envs if e["id"] == ENV_ID)
    draft = {"id": env["id"], "name": env["name"], "robots": env["robots"], "cameras": env["cameras"]}
    url = f"ws://localhost:7860/api/projects/{PROJECT}/runtime/ws?hz=2"
    async with websockets.connect(url, max_size=None, ping_interval=None) as ws:
        acks: dict[str, asyncio.Future] = {}

        async def reader():
            async for msg in ws:
                if isinstance(msg, bytes):
                    continue
                m = json.loads(msg)
                if m.get("type") == "ack":
                    f = acks.pop(m["request_id"], None)
                    if f and not f.done():
                        f.set_result(m)
                else:
                    s = json.dumps(m)
                    log("evt", s[:300])

        rt = asyncio.create_task(reader())

        async def send(cmd, timeout=600, **kw):
            rid = uuid.uuid4().hex
            fut = asyncio.get_running_loop().create_future()
            acks[rid] = fut
            await ws.send(json.dumps({"command": cmd, "request_id": rid, **kw}))
            ack = await asyncio.wait_for(fut, timeout)
            log("ack", cmd, "ok" if ack["ok"] else f"FAILED {ack.get('error')}")
            if not ack["ok"]:
                raise SystemExit(f"{cmd} failed")
            return ack

        t_load = time.time()
        await send("load_environment", environment=draft, unload_incompatible=False)
        # SAFETY 2: the backend log must show the follower serial connected as role=follower
        # The main process logs only the arm it opens itself = the LEADER; the follower lives in an owner subprocess.
        roles = connected_roles(t_load)
        holders = {s: port_holders(by_id_port(s)) for s in (FOLLOWER_SERIAL, LEADER_SERIAL)}
        main_pid = studio_main_pid()
        log("connected roles (main-process log):", roles, "port holders:", holders, "main pid:", main_pid)
        ok = (roles == {LEADER_SERIAL: "leader"}
              and main_pid in holders[LEADER_SERIAL]
              and holders[FOLLOWER_SERIAL] and main_pid not in holders[FOLLOWER_SERIAL])
        if not ok:
            await send("unload_environment")
            raise SystemExit(f"ABORT: arm identity check failed; environment unloaded, no action sent")
        log("arm identity check PASSED: follower 5B8E in owner process, leader 5C93 in main process")
        await send("load_model", model_id=MODEL, backend="openvino", device="GPU")
        log(f"model {MODEL} loaded; starting control, task={TASK!r}, {RUN_S}s")
        await send("set_control", control={"type": "model", "task": TASK, "hz": 30})
        t0 = time.time()
        while time.time() - t0 < RUN_S and not os.path.exists(STOP_FILE):
            await asyncio.sleep(0.2)
        await send("set_control", control=None)
        log("model STOPPED; session held open (arm keeps torque). touch STOP to end session")
        while not os.path.exists(STOP_FILE):
            await asyncio.sleep(0.5)
        log("STOP file seen: closing session")
        rt.cancel()


asyncio.run(main())
