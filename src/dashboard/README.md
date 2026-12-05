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

## Where each panel gets its data

| Panel | Source | Written by |
|---|---|---|
| Control loop, cycle time, recoveries, plates, accuracy | `runs/dashboard/events.jsonl` | `dashboard.emit.state()` / `brick()` from the sort loop |
| Live camera | `runs/dashboard/live.jpg` | `dashboard.emit.frame(jpeg_bytes)` |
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

`truth` is the real label when you know it (for a judged run, set it from the brick you put down); the accuracy
tile counts only bricks with a truth. Energy per brick needs `telemetry.py` running during the run.
