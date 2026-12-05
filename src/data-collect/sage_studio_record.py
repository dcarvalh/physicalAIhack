"""Record an unloaded SO-101 trial for SAGE while Physical AI Studio teleoperates the follower.

Studio's own teleop drives the follower (the same control as the Teleoperate button in
the UI, including its grace period that closes the leader-follower gap slowly). This
script only opens a Studio runtime session over the backend websocket, loads the
station's two arms without cameras, switches teleop on and records what the session
streams: the follower's measured joints and the target Studio last commanded.

Run it with the Studio backend's Python, which has ``websockets``:

    ~/physical-ai-studio/application/backend/.venv/bin/python \
        src/data-collect/sage_studio_record.py --output src/data-collect/captures/sage --run NAME
"""

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import websockets
from sage_data import run_directory, write_csv, write_json, write_sage_logs
from sage_record import angles, joint_map
from so101_joints import JOINT_NAMES, JOINTS
from teleop import terminal_keys

WS_HZ_MAX = 60  # Studio caps the runtime websocket's sampling rate here.


def get_json(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def pick(items, wanted, what):
    if wanted:
        items = [item for item in items if wanted in (item["id"], item["name"])]
    if len(items) != 1:
        names = ", ".join(f"{item['name']} ({item['id']})" for item in items) or "none"
        raise ValueError(f"Expected one {what}, found: {names}. Pass --{what} NAME_OR_ID.")
    return items[0]


async def holding_sessions(ws_base, robot_ids):
    async with websockets.connect(f"{ws_base}/api/runtime/sessions/ws") as ws:
        sessions = json.loads(await ws.recv())["sessions"]
    return [s for s in sessions if set(s["robot_ids"]) & set(robot_ids)]


class Session:
    """One Studio runtime session: commands with acks, observations into a list."""

    def __init__(self, ws):
        self.ws = ws
        self.acks = {}
        self.recording = None  # a list while recording
        self.latest = None
        self.errors = []
        self.reader = asyncio.create_task(self._read())

    async def _read(self):
        async for message in self.ws:
            received = time.monotonic()
            if isinstance(message, bytes):
                size = int.from_bytes(message[:4], "big")
                header = json.loads(message[4:4 + size])
                if header.get("state") is None:
                    continue
                sample = {"received": received, "timestamp": header["timestamp"],
                          "state": header["state"], "action": header["action"]}
                self.latest = sample
                if self.recording is not None:
                    self.recording.append(sample)
                continue
            data = json.loads(message)
            if data.get("type") == "ack":
                future = self.acks.pop(data["request_id"], None)
                if future and not future.done():
                    future.set_result(data)
            elif data.get("type") == "error":
                self.errors.append(data)
                print(f"\nStudio error: {data}", flush=True)

    async def command(self, command, timeout=60, **fields):
        request_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.acks[request_id] = future
        await self.ws.send(json.dumps({"command": command, "request_id": request_id, **fields}))
        ack = await asyncio.wait_for(future, timeout)
        if not ack["ok"]:
            raise RuntimeError(f"Studio refused {command}: {ack['error']}")
        return ack.get("result")


def vectors(samples, key):
    return np.array([[s[key][name] for name in JOINTS] for s in samples], dtype=float)


def save_capture(path, samples, endpoints, metadata):
    # Studio sends a message per tick only when the joints changed; skip any before teleop's first target.
    samples = [s for s in samples if s["action"] is not None]
    times = np.array([s["received"] for s in samples])
    times = times - times[0]
    state, action = vectors(samples, "state"), vectors(samples, "action")
    positions = angles(state, endpoints)
    velocity = np.gradient(positions, times, axis=0)
    torque = np.zeros_like(positions)  # Studio does not stream motor current.
    write_sage_logs(path, times * 1e6, angles(action, endpoints), times * 1e6, positions, velocity, torque)
    write_csv(path / "event.csv", ("type", "timestamp", "event"), [
        ("EVENT", 0, "CONTROL_MODE_ENABLE"),
        ("EVENT", 0, "MOTION_START"),
        ("EVENT", times[-1] * 1e6, "DISABLE"),
    ])
    with (path / "studio_stream.jsonl").open("w") as stream:
        for sample in samples:
            stream.write(json.dumps(sample) + "\n")
    gaps = np.diff(times)
    write_json(path / "capture.json", {
        **metadata,
        "format_version": 1,
        "source": "physical-ai-studio teleop over the runtime websocket",
        "payload": "empty_gripper",
        "position_unit": "rad",
        "timestamp_unit": "us",
        "timestamps": "host monotonic at websocket receipt; Studio's own stamp per sample is in studio_stream.jsonl",
        "control": "the target in Studio's store when the state was sampled (leader reading, due one teleop tick later)",
        "velocity": "finite differences of measured positions",
        "torque": "not available from Studio; written as zeros",
        "joint_map_rad": dict(zip(JOINT_NAMES, endpoints.tolist(), strict=True)),
        "state_samples": len(samples),
        "command_samples": len(samples),
        "duration_s": float(times[-1]),
        "median_state_hz": float(1 / np.median(gaps)),
        "max_state_gap_s": float(np.max(gaps)),
    })


async def record(args, endpoints):
    base = args.backend.rstrip("/")
    ws_base = "ws" + base.removeprefix("http")
    project = pick(get_json(f"{base}/api/projects"), args.project, "project")
    environments = get_json(f"{base}/api/projects/{project['id']}/environments")
    environment = pick(environments, args.environment, "environment")
    if len(environment["robots"]) != 1 or not environment["robots"][0].get("tele_operator"):
        raise ValueError("The environment needs one follower with a leader as its teleoperator.")
    robot = environment["robots"][0]
    robot_ids = [robot["robot_id"], robot["tele_operator"].get("robot_id")]
    holders = await holding_sessions(ws_base, robot_ids)
    if holders and not args.take_over:
        raise ValueError(
            "A Studio session holds the arms (" + ", ".join(h["session_id"] for h in holders)
            + "). Unload the environment in the Studio UI, or pass --take-over to close that session."
        )
    for holder in holders:
        print(f"Closing Studio session {holder['session_id']} ({holder['environment_name']})")
        urlopen(f"{base}/api/runtime/sessions/{holder['session_id']}/stop", data=b"", timeout=30).close()
    if holders:
        await asyncio.sleep(2)

    print(f"Project {project['name']}, environment {environment['name']} (arms only).")
    print("Teleop energizes the follower. Keep both arms clear and the follower power switch within reach.")
    if input("Station operator: type CONNECT when ready: ").strip() != "CONNECT":
        return None
    hz = min(args.hz, WS_HZ_MAX)
    url = f"{ws_base}/api/projects/{project['id']}/runtime/ws?hz={hz}"
    async with websockets.connect(url, max_size=None) as ws:
        session = Session(ws)
        draft = {"name": environment["name"], "robots": environment["robots"], "cameras": []}
        await session.command("load_environment", timeout=120, environment=draft)
        await session.command("set_control", control={"type": "teleop", "hz": 100, "grace_s": args.grace})
        print(f"Teleop on. The follower closes the gap to the leader over {args.grace:g} s.", flush=True)
        samples = None
        try:
            with terminal_keys() as poll:
                print("Press s to record, f to save, x to discard.", flush=True)
                while (key := poll()) != "s":
                    if key == "x":
                        return None
                    await asyncio.sleep(0.02)
                session.recording = []
                start = time.monotonic()
                print("RECORDING: move the leader now.", flush=True)
                while True:
                    key = poll()
                    if key == "x":
                        print("Discarded.", flush=True)
                        return None
                    if key == "f" or time.monotonic() - start >= args.duration:
                        break
                    if session.reader.done():
                        raise RuntimeError("The Studio session closed during the recording.")
                    await asyncio.sleep(0.02)
                samples, session.recording = session.recording, None
        finally:
            # Null control holds the follower where it is; unloading keeps its torque on.
            try:
                await session.command("set_control", control=None)
                await session.command("unload_environment", timeout=60)
            except Exception as error:  # noqa: BLE001 - report and still close the socket
                print(f"Could not hand back the arms cleanly: {error}", flush=True)
            session.reader.cancel()
    if len(samples) < 2:
        raise ValueError("The recording ended before two samples arrived.")
    return samples, {"project": project["name"], "environment": environment["name"],
                     "requested_hz": hz, "teleop_hz": 100, "grace_s": args.grace,
                     "follower_robot_id": robot_ids[0], "leader_robot_id": robot_ids[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="http://127.0.0.1:7860", help="Studio backend URL")
    parser.add_argument("--project", help="Studio project name or ID (default: the only one)")
    parser.add_argument("--environment", help="Studio environment name or ID (default: the only one)")
    parser.add_argument("--take-over", action="store_true",
                        help="Close any Studio session holding the arms (for example the UI's)")
    parser.add_argument("--output", type=Path, required=True, help="SAGE capture root")
    parser.add_argument("--run", required=True, help="Unique name for this recording")
    parser.add_argument("--hz", type=int, default=50, help="Sampling rate (Studio allows up to 60)")
    parser.add_argument("--duration", type=float, default=60, help="Maximum recording seconds")
    parser.add_argument("--grace", type=float, default=3, help="Seconds Studio takes to close the start gap")
    parser.add_argument("--joint-map", type=Path, help="JSON with calibrated endpoint angles")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Use letters, digits, underscores or hyphens in the run name.")
    if not 1 <= args.hz <= WS_HZ_MAX or not 1 <= args.duration <= 300:
        parser.error(f"Use 1–{WS_HZ_MAX} Hz and a duration of 1–300 seconds.")
    if not sys.stdin.isatty():
        parser.error("Run this from an interactive terminal.")
    destination = args.output / "real" / "so101" / "custom" / args.run
    if destination.exists():
        parser.error(f"Choose a new run directory: {destination}")
    try:
        endpoints = joint_map(args.joint_map)
        result = asyncio.run(record(args, endpoints))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
    if result is None:
        print("Nothing saved.")
        return
    samples, metadata = result
    metadata["joint_map_source"] = args.joint_map.name if args.joint_map else "workshop_nominal"
    with run_directory(destination) as staging:
        save_capture(staging, samples, endpoints, metadata)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
