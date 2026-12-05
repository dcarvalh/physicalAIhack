#!/usr/bin/env bash
# Run the pick -> inspect -> place recorder from a terminal, no Claude needed.
#   bash src/vla/record.sh                  # real data: ~/vla-recordings/pick + place (resumes)
#   bash src/vla/record.sh --name pick_test --place-name place_test   # throwaway test
# Extra args go to record_pick.py. Log: ~/vla-recordings/record.log
cd "$(dirname "$0")/../.." || exit 1
export DISPLAY=${DISPLAY:-:0} QT_QPA_PLATFORM=xcb
export XAUTHORITY=${XAUTHORITY:-$(ls /run/user/$(id -u)/.mutter-Xwaylandauth.* 2>/dev/null | head -1)}
VENV=~/physical-ai-studio/application/backend/.venv
export QT_QPA_PLATFORM_PLUGIN_PATH=$VENV/lib/python3.13/site-packages/cv2/qt/plugins/platforms
if pgrep -f "python -u src/vla/record_pick" >/dev/null; then echo "record_pick.py is already running"; exit 1; fi
mkdir -p ~/vla-recordings
"$VENV/bin/python" -u src/vla/record_pick.py "$@" 2>&1 | tee -a ~/vla-recordings/record.log \
  | grep --line-buffered -v -E "^W1205|TorchCodec|QFont|Qt no longer|Svt\[|mp4 @|clamped to be safe|goal_pos"
