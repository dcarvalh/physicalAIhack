# Interfaces

How the parts of the project talk to each other. Agree on these before building; update this file in the same commit as any change, and message `all`.

<!-- Example:
## vision → control
HTTP POST http://localhost:8000/detections
Body: {"objects": [{"label": str, "x": float, "y": float}]}
Owner: Michal
-->

## sort loop → dashboard
Files under `runs/dashboard/` (gitignored), written with `src/dashboard/emit.py` (stdlib only, `PYTHONPATH=src`):
- `events.jsonl`, one JSON object per line, all with `t` (unix s) and `type`:
  - `{"type":"state","state":"HOME|PRESENT|FREEZE|INSPECT|UNROTATE|PLACE|RETURN|DONE|STOP|HOMING|ESTOP","brick":int|str,"note":str}` ← `emit.state()`
  - `{"type":"brick","brick":..,"verdict":"good|bad","plate":"green|blue","truth":"good|bad"|null,"cycle_s":float,"retries":int,"reinspections":int,"policy_ms":float|null}` ← `emit.brick()`
  - `{"type":"log","text":str}` ← `emit.log()`
  - Tries vs bricks (6 Dec ~11:45): every pick attempt is a TRY; a BRICK is counted only when placed. `brick` events = placed bricks only (`retries` = failed tries since the previous placed brick). `state` events carry `brick` = the number the brick being worked on will get (placed + 1), so a PRESENT with the same number again = the last try failed; PRESENT's `note` is `"try N"`. A failed try logs `{"type":"log","text":"try N: no grasp (<judge status>)"}` (or `dropped?` / `place timeout`); `"pick failed"` is no longer sent.
  - Stop states (6 Dec): `STOP` (Ctrl+C / src/vla/STOP seen) -> `HOMING` (brick dropped, gliding to the pick start pose) -> `HOME` (note "stopped: ..."); a finished batch: `DONE` -> `HOMING` -> `HOME`; `ESTOP` (Ctrl+C twice / src/vla/ESTOP): frozen where it is.
- `live.jpg`: latest camera frame ← `emit.frame(jpeg_bytes)` (atomic replace).
- `joints.json`: `{"t": unix_s, "values": {"shoulder_pan": .., "gripper": ..}}` in LeRobot normalized units ← `emit.joints(obs)` (10 Hz max); drives the 3D twin.
- `sim.jpg`: latest Isaac Sim render ← `emit.sim_frame(jpeg_bytes)`; without it the dashboard plays the newest `docs/videos/isaac*.mp4` (make one with `src/dashboard/sim_video.py EPISODE.h5`).
The dashboard also reads `runs/inspect/decisions.jsonl` (vision.inspector), `runs/telemetry-*.csv` and `runs/bench/bench-*.json` as they are.
Server: `python src/dashboard/server.py`, http://localhost:8765. Owner: Peter.

## sort loop → voice
`src/voice/narrator.py` (own process) reads the same `runs/dashboard/events.jsonl` plus `runs/inspect/decisions.jsonl`.
It relies on: state names above, `brick` as an int, `log` text containing "pick failed", and sort_cycle naming
inspection views `b{n:03d}v{k:02d}` in decisions.jsonl. Mute: `runs/voice/MUTE` exists. Owner: Peter.
