#!/usr/bin/env bash
# Sort loop with the Pi0.5 policies (test pipeline, 6 Dec 2026). The MVP (tag mvp-v1, SmolVLA) is not changed:
# this calls the same sort_master.py and only passes other model paths and its own log folder.
#
#   src/vla/sort_pi05.sh                      # dry run: checks only, nothing moves
#   src/vla/sort_pi05.sh --real --bricks 3    # real run (starts at once)
#   PICK=~/vla-models/pi05_pick_2cam_v1/exports/openvino src/vla/sort_pi05.sh --real   # another pick model
#
# Defaults: pick = pi05_pick_2cam_v2_e3 (multi-brick data, 3 epochs, val action error 4.96),
#           place = pi05_place_2cam_v1, detector = v5 per-view (DETECTOR=mvp for the MVP inspector).
#           Logs: runs/sort_pi05/<time>.
# Models are not in git; they are fetched from the Modal volume into ~/vla-models/<name>/ (STUDIO_BUGS #4).
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"   # the checkout with models/ and data/ (main)
PICK="${PICK:-$HOME/vla-models/pi05_pick_2cam_v2_e3/exports/openvino}"
PLACE="${PLACE:-$HOME/vla-models/pi05_place_2cam_v1/exports/openvino}"
DETECTOR="${DETECTOR:-v5}"
OUT="${OUT:-runs/sort_pi05/$(date +%m%d-%H%M)}"
for m in "$PICK" "$PLACE"; do
  [[ -f "$m/manifest.json" ]] || { echo "missing model: $m" >&2; exit 1; }
done
echo "pi0.5 sort: pick $PICK"
echo "            place $PLACE"
echo "            detector $DETECTOR"
echo "            logs $OUT"
cd "$ROOT"
exec python3 src/vla/sort_master.py "$@" -- --pick-model "$PICK" --place-model "$PLACE" --out "$OUT" --detector "$DETECTOR"
