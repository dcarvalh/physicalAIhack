#!/bin/bash
# Import a LeRobot v3 dataset folder into Physical AI Studio (project EWBN #3) through its API.
#   usage: studio_import.sh <dataset_dir> <studio_name> "<default task>"
# Per-episode tasks in the dataset are kept; the default task only fills empty ones.
# Note: while waiting for finalize, the job reports status "pending" with
# payload.step "awaiting_user_review" (that is not a status value).
set -e
S=${STUDIO:-http://127.0.0.1:7860}
PROJ=${PROJ:-a8d6bf43-5b76-47e8-b3ac-56f4475f7b5b}
ENV_ID=${ENV_ID:-f04e7e6c-37e5-4bce-a8a0-e959134be098}
src=$(realpath "$1"); name=$2; task=$3
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
(cd "$(dirname "$src")" && zip -qr -0 "$tmp/$name.zip" "$(basename "$src")")
job=$(curl -sf -X POST "$S/api/projects/$PROJ/imports/datasets:prepare" --form-string format_hint=auto \
      --form-string "dataset_name=$name" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d.get("job_id") or d["id"])')
echo "import job $job"
curl -sf -X PUT "$S/api/projects/$PROJ/imports/datasets/$job:upload" -F "archive=@$tmp/$name.zip" >/dev/null
state(){ curl -s "$S/api/jobs/$job" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["payload"].get("step") if d["status"]=="pending" else d["status"], d.get("message"))'; }
wait_for(){ while :; do st=$(state); case "$st" in $1*|failed*|canceled*) echo "$st"; break;; esac; sleep 3; done; }
wait_for awaiting_user_review
curl -sf -X POST "$S/api/projects/$PROJ/imports/datasets/$job:finalize" -H 'Content-Type: application/json' \
     -d "{\"environment_id\":\"$ENV_ID\",\"default_task\":\"$task\"}" >/dev/null
wait_for completed
