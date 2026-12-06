#!/usr/bin/env bash
# After an arm run (Phase B/D): copy the newest sort run + telemetry into docs/efficiency_20261205/runs/<name>/ and
# print the numbers the keep rules need (arm wait per chunk, late ticks, phase times, J per brick).
#   bash src/metrics/collect_run.sh b1_pi05_sync
set -eu
cd "$(git rev-parse --show-toplevel)"
name=${1:?usage: collect_run.sh <name>}
run=$(ls -td runs/sort*/*/ 2>/dev/null | head -1)
tel=$(ls -t runs/telemetry-*.csv 2>/dev/null | head -1 || true)
[ -n "$run" ] || { echo "no runs/sort*/ run found"; exit 1; }
dst=docs/efficiency_20261205/runs/$name
mkdir -p "$dst"
cp "$run/cycles.jsonl" "$dst/" && [ -f "$run/run.log" ] && cp "$run/run.log" "$dst/" || true
[ -n "$tel" ] && cp "$tel" "$dst/"
PYTHONPATH=src python3 - "$dst" <<'PY'
import json, sys, csv, glob
from pathlib import Path
sys.path.insert(0, "src/dashboard")
import server
d = Path(sys.argv[1]); s = server.run_summary(d / "cycles.jsonl")
rows = [json.loads(l) for l in (d / "cycles.jsonl").read_text().splitlines() if l.strip()]
tel = sorted(glob.glob(str(d / "telemetry-*.csv")))
if tel and rows:   # whole-package J over the run, per brick
    r = list(csv.DictReader(open(tel[-1]))); jcol = next((k for k in r[0] if k.startswith("package") and k.endswith("_J")), None)
    if jcol and len(r) > 1:
        s["j_per_brick_run_avg"] = round((float(r[-1][jcol]) - float(r[0][jcol])) / len(rows), 1)
        s["avg_watts"] = round((float(r[-1][jcol]) - float(r[0][jcol])) / (float(r[-1]["t"]) - float(r[0]["t"])), 1)
        s["max_temp_c"] = max(float(x["pkg_C"]) for x in r if x.get("pkg_C"))
(d / "SUMMARY.json").write_text(json.dumps(s, indent=1))
print(json.dumps(s, indent=1))
print("KEEP async if stall_ms ~0, late_ticks <= 2 per phase and motion looked no worse.")
PY
echo "copied to $dst; commit it: git add $dst && git commit -m 'efficiency: run $name' && git push"
