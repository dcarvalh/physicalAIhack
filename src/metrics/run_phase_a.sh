#!/usr/bin/env bash
# Phase A of docs/PLAN_WHILE_PICK_TRAINS.md in one go (no arm): Pi0.5 bench, soak, benchmark_app, compile cache.
# Records the conditions, keeps going past a failed step, copies everything to docs/efficiency_20261205/pi05/,
# commits and pushes. ~55 min. Make the INT8 copies (A1) and check their accuracy (A2) first.
#
#   PICK8=~/int8_variants/pi05_pick/openvino_int8 PLACE8=~/int8_variants/pi05_place/openvino_int8 \
#     bash src/metrics/run_phase_a.sh            # INT8 dirs optional
#   QUICK=1 bash src/metrics/run_phase_a.sh      # 2-min smoke run of every step (nothing committed)
set -u
cd "$(git rev-parse --show-toplevel)"
PY=${PY:-$HOME/physical-ai-studio/application/backend/.venv/bin/python}
P5=${P5:-$HOME/vla-models}
PICK=${PICK:-$P5/pi05_pick_2cam_v1/exports/openvino}
PLACE=${PLACE:-$P5/pi05_place_2cam_v1/exports/openvino}
OUT=docs/efficiency_20261205/pi05
QUICK=${QUICK:-0}
mkdir -p "$OUT" runs/bench
LOG=$OUT/run_phase_a.log
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
step() { local name=$1; shift; say "START $name: $*"; if "$@" 2>&1 | tee -a "$LOG"; then say "OK $name"; else say "FAILED $name (continuing)"; fi; }

INT8=()
[ -n "${PICK8:-}" ] && [ -d "${PICK8/#\~/$HOME}" ] && INT8+=(--int8 "pick=$PICK8")
[ -n "${PLACE8:-}" ] && [ -d "${PLACE8/#\~/$HOME}" ] && INT8+=(--int8 "place=$PLACE8")
if [ "$QUICK" = 1 ]; then N=(--n-policy 3 --n-patchcore 20 --idle-s 3 --cool-s 0 --concurrent-s 5 --policy-devices GPU); SOAK=30; T=3
else N=(--n-policy 20 --idle-s 20); SOAK=600; T=15; fi

# ---- conditions (judges ask: on battery? which power profile? anything else running?)
{
  echo "# Phase A conditions ($(date '+%Y-%m-%d %H:%M'))"
  echo "- git: $(git rev-parse --short HEAD)"
  echo "- AC power: $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1) (1 = plugged in)"
  echo "- power profile: $(powerprofilesctl get 2>/dev/null || cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo unknown)"
  echo "- RAPL readable: $( [ -r /sys/class/powercap/intel-rapl:0/energy_uj ] && echo yes || echo NO)"
  echo "- Studio backend running: $(pgrep -f 'physical-ai-studio' >/dev/null && echo YES-stop-it || echo no)"
  echo "- sort loop running: $(pgrep -f sort_cycle.py >/dev/null && echo YES || echo no)"
  echo "- pick: $PICK"; echo "- place: $PLACE"; echo "- int8: ${INT8[*]:-none}"
  echo "- OpenVINO: $($PY -c 'import openvino as o; print(o.get_version())' 2>/dev/null)"
} > "$OUT/CONDITIONS.md"
cat "$OUT/CONDITIONS.md" | tee -a "$LOG"
grep -q "YES" "$OUT/CONDITIONS.md" && say "WARNING: something else is running (see above); numbers will be skewed. Ctrl+C within 10 s to stop." && sleep 10
grep -q "RAPL readable: NO" "$OUT/CONDITIONS.md" && say "WARNING: no power numbers. Run: sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj"

step A3_bench   "$PY" -m metrics.bench_models --pick-model "$PICK" --place-model "$PLACE" "${INT8[@]}" "${N[@]}" --md "$OUT/RESULTS_PI05.md"
step A4_soak    "$PY" -m metrics.bench_models --only soak --soak "$SOAK" --pick-model "$PICK" --idle-s 10 --md "$OUT/SOAK_PI05.md"
step A5_bapp    "$PY" -m metrics.ov_benchmark_app --seconds "$T" --md "$OUT/BENCHMARK_APP.md"
step A5_cache5  "$PY" -m metrics.bench_models --only compile --pick-model "$PICK" --place-model "$PLACE" --idle-s 0 --md "$OUT/COMPILE_PI05.md"
step A5_cacheS  "$PY" -m metrics.bench_models --only compile --idle-s 0 --md "$OUT/COMPILE_SMOLVLA.md"

NEW=$(find runs/bench -newer "$OUT/CONDITIONS.md" -type f)
[ -n "$NEW" ] && cp $NEW "$OUT/"
say "files: $(ls "$OUT" | tr '\n' ' ')"
if [ "$QUICK" = 1 ]; then
  rm -f $NEW; rm -rf "$OUT"; echo "QUICK run OK if no FAILED steps above; its files were deleted, nothing committed."; exit 0
fi
git add "$OUT" && git commit -q -m "efficiency: Phase A Pi0.5 bench, soak, benchmark_app, compile cache" -- "$OUT" \
  && { git pull --rebase --autostash -q && git push -q; } && say "committed and pushed $OUT"
bash AGENTS/send.sh Peter "done: Phase A, $OUT (RESULTS_PI05.md, SOAK_PI05.md, BENCHMARK_APP.md, COMPILE_*.md, CONDITIONS.md, log). FAILED steps: $(grep -c FAILED "$LOG")" || true
