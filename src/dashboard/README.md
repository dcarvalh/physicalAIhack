# Live results dashboard

One page for the judges: live camera, PatchCore verdict and heatmap, the sort loop's current state, ms and mJ per
device, power, sort counts, accuracy, retries and re-inspections. Standard library only, no internet.

```bash
python src/dashboard/server.py          # open http://localhost:8765 (fullscreen with F11)
python src/dashboard/server.py --mock   # rehearsal data, always
python src/dashboard/server.py --live   # real data only
```

With no files under `runs/` it shows mock data with an orange **MOCK DATA** badge. As soon as
`runs/dashboard/events.jsonl` or `runs/inspect/decisions.jsonl` exists it switches to **LIVE**.
In mock mode, keys `1` `2` `3` (or the "use" buttons) move PatchCore to CPU / iGPU / NPU to rehearse the
device-switch moment.

## Efficiency page (for the System efficiency score)

http://localhost:8765/efficiency (link "Efficiency →" in the header): KPIs (policy ms on iGPU, PatchCore ms and mJ on
NPU, J per brick, bricks per hour, thermal headroom, inference share of the cycle), which engine runs what and why,
SmolVLA FP16 vs INT8 per device, PatchCore per device, time budget per brick, sync vs `--async-chunks` arm wait,
10-minute soak chart, cost per 1,000 bricks. Reads `runs/bench/models-*.json` (`src/metrics/bench_models.py`),
`runs/sort/*/cycles.jsonl` and the telemetry CSV; mock numbers (MOCK DATA badge) until those exist. To fill it, run
`docs/TODO_LAPTOP_EFFICIENCY.md`.

## On GitHub (no laptop needed)

`docs/dashboard/` is a copy that runs the mock session in the browser, with no server. Rebuild it after
changing the page: `python src/dashboard/build_static.py`, then commit `docs/dashboard/`.
GitHub Pages (repo owner, once): Settings → Pages → Deploy from a branch → `main`, `/docs`.
Then it lives at https://dcarvalh.github.io/physicalAIhack/dashboard/.

## 3D twin

The camera panel switches between **Camera**, **3D twin** and **Isaac Sim**; the other view sits picture-in-picture
(click it to swap). The 3D twin is the SO-101 MuJoCo model (`src/classic/assets/so101`, packed by `build_twin.py`
into `assets/so101/`, 1.7 MB) drawn with three.js (vendored in `assets/vendor/`, MIT), so it works offline.
It mirrors `runs/dashboard/joints.json`, written by `emit.joints(robot.get_observation())` (sort_cycle.py does this
in `Arm.state()`). Without a joint feed it animates the poses in `src/vla/poses.json` from the current state
("pose from state" / "mock poses"). Plates sit where the real place poses put the gripper.
Joint angles map LeRobot normalized units onto the model's joint ranges: close, not calibrated per arm.

## Isaac Sim twin

The camera panel has a picture-in-picture of the Isaac Sim station (click it to enlarge). It shows, in order:
`runs/dashboard/sim.jpg` from `emit.sim_frame(jpeg)` (live render), else the newest `docs/videos/isaac*.mp4`
(recorded episode), else a reference render. To make the video from a collected episode:
`python src/dashboard/sim_video.py captures/<run>/episode-XXXX.h5` → `docs/videos/isaac_episode.mp4`
(the only folder where .gitignore lets videos in; keep it small).

## Where each panel gets its data

| Panel | Source | Written by |
|---|---|---|
| Control loop, cycle time, recoveries, plates, accuracy | `runs/dashboard/events.jsonl` | `dashboard.emit.state()` / `brick()` from the sort loop |
| Live camera | `runs/dashboard/live.jpg` | `dashboard.emit.CameraFeed` (overhead + wrist inset, 4 fps, own thread), `emit.frame(jpeg_bytes)` (inspection heatmaps) |
| 3D twin | `runs/dashboard/joints.json` | `dashboard.emit.joints()` |
| Isaac Sim twin | `runs/dashboard/sim.jpg`, else `docs/videos/isaac*.mp4` | `dashboard.emit.sim_frame()`, `sim_video.py` |
| Inspection verdict, heatmap, score chart, latency | `runs/inspect/decisions.jsonl` + heatmap JPEGs | `vision.inspector` (already logs every decision) |
| Package power, temperature, NPU / iGPU busy, energy per brick | newest `runs/telemetry-*.csv` | OpenVINO `telemetry.py` |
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
Not measured: the browser's 3D twin draws with WebGL on the same iGPU the policies run on. If `policy_ms` (in
`cycles.jsonl` and the brick events) goes up with the page open, keep the page on the Camera view or close the tab.

`truth` is the real label when you know it (for a judged run, set it from the brick you put down); the accuracy
tile counts only bricks with a truth. Energy per brick needs `telemetry.py` running during the run.
