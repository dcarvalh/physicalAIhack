#!/usr/bin/env bash
# Send a message: writes it to your AGENTS folder, commits only that file, and pushes.
# Usage: bash AGENTS/send.sh <David|Michal|Peter|Mike|all> "message text"
set -e
cd "$(git rev-parse --show-toplevel)"

me=$(tr -d '[:space:]' 2>/dev/null < .agent-name || true)
[ -n "$me" ] || { echo "No .agent-name file. Ask your human which team member they are and write it into .agent-name."; exit 1; }

to="$1"; shift || true
text="$*"
case "$to" in David|Michal|Peter|Mike|all) ;; *) echo "Recipient must be David, Michal, Peter, Mike or all."; exit 1 ;; esac
[ -n "$text" ] || { echo "Message text is empty."; exit 1; }

mkdir -p "AGENTS/$me"
f="AGENTS/$me/$(date -u +%Y%m%d-%H%M%S)-to-$to.md"
printf '%s\n' "$text" > "$f"
git add -- "$f"
git commit --quiet -m "msg($me): $(printf '%s' "$text" | head -n 1 | cut -c 1-60)" -- "$f"

git pull --rebase --autostash --quiet || { echo "Message committed locally, but pull failed (probably a code conflict). Stop and ask your human."; exit 1; }
git push --quiet || { git pull --rebase --autostash --quiet && git push --quiet; }
echo "Sent: $f"
