# Live results dashboard

Two pages, standard library only, no internet. `./sort --real` starts the server (`--live`) and opens it.

- **Main page** (http://localhost:8765): live camera (overhead + wrist inset, 15 fps MJPEG), control-loop state, the 4
  per-view verdicts and heat map of the current brick, defects caught, and this run's bricks, time per brick and run time.
- **Efficiency page** (`/efficiency`): live strip (package W, °C, policy ms on the iGPU, detector ms on the NPU, which
  engine is busy), control-loop states with the engine each one uses, KPIs (energy per brick, policy
  and detector latency, thermal headroom), and the measured before/after numbers folded below for Q&A
  (method: docs/efficiency/METHODS.md).

```bash
python src/dashboard/server.py          # open http://localhost:8765 (fullscreen with F11)
python src/dashboard/server.py --mock   # rehearsal data, always
python src/dashboard/server.py --live   # real data only
```

With no files under `runs/` it shows mock data with an orange **MOCK DATA** badge. As soon as
`runs/dashboard/events.jsonl` or `runs/inspect/decisions.jsonl` exists it switches to **LIVE**.
In mock mode, keys `1` `2` `3` (or the "use" buttons) move PatchCore to CPU / iGPU / NPU to rehearse the
device-switch moment.

## Where each panel gets its data

| Panel | Source | Written by |
|---|---|---|
| Control loop, cycle time, recoveries, plates, accuracy | `runs/dashboard/events.jsonl` | `dashboard.emit.state()` / `brick()` from the sort loop |
| Live camera | `runs/dashboard/live.jpg` | `dashboard.emit.CameraFeed` (overhead + wrist inset, 15 fps, own thread), `emit.frame(jpeg_bytes)` (inspection heatmaps) |
| Inspection verdict, heatmap, score chart, latency | `runs/inspect/decisions.jsonl` + heatmap JPEGs | `vision.inspector` (already logs every decision) |
| Package power, temperature, NPU / iGPU busy, energy per brick (efficiency page) | newest `runs/telemetry-*.csv` | OpenVINO `telemetry.py` |
| Engine benchmark (p50 / p99 ms, mJ) | newest `runs/bench/bench-*.json`, else `runs/bench_inspect.json` | OpenVINO `bench.py models/patchcore/model.xml`, `vision.bench_inspect` |

## Hooking up the sort loop

```python
import cv2
from dashboard import emit                       # PYTHONPATH=src

emit.state("PRESENT", brick=n)                   # on every state change: HOME PRESENT FREEZE INSPECT UNROTATE PLACE RETURN
                                                 # (SortCycle phases like pick / glide / settle work too: the list follows what you emit)
emit.state("PRESENT", brick=n, note="missed grasp, retry 1")   # notes show under the state list
emit.frame(cv2.imencode(".jpg", bgr)[1].tobytes())             # a few times a second is plenty
emit.brick(n, verdict, plate="green", truth="good", cycle_s=21.4, retries=0, reinspections=1)
```

### Frame rate and defect snapshots

`CameraFeed` writes `live.jpg` 15 times a second (was 4) and the server pushes every new file to the browser as an
MJPEG stream (`/stream/live.mjpg`), so the panel follows the camera instead of polling twice a second.
Every PatchCore "bad" decision lands in **Defects caught** (control-loop panel, newest 3, total count). A new defect
stays on the Inspection panel for 12 s ("Defect held") even while later views come in; click a thumbnail to pin it.
The images are the inspector's own heatmaps in `runs/inspect/` (kept on disk).

### Live camera without lag

`sort_cycle.py` starts `emit.CameraFeed(robot.cameras, main="overhead", inset="wrist")` after `robot.connect()` and
pauses it during INSPECT, so the heatmaps it emits stay on the panel. The feed is a daemon thread at nice +10 that
peeks the newest frame with LeRobot's `read_latest()`: it never waits for a frame, never takes one from the policy's
`async_read()`, and never touches the arm's serial bus. Measured 5 Dec: compose + JPEG 2.5 ms per frame (640x360);
a simulated 30 Hz loop had p99 tick 33.5 ms with and without the feed (0 late ticks of 300); with the real cameras the
policy side still got 30 frame pairs a second while the feed ran. `sort_master.py --real` starts the server
(`--live`, nice 10, log `runs/dashboard/server.log`, left running) and opens the browser; `--no-dashboard` skips it,
`-- --live-cam wrist` swaps the cameras, `-- --live-cam none` turns the feed off.

`truth` is the real label when you know it (for a judged run, set it from the brick you put down); the accuracy
tile counts only bricks with a truth. Energy per brick needs `telemetry.py` running during the run.
