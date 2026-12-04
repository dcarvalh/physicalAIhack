#!/usr/bin/env bash
# Pull, then print messages to you (or to all) that you haven't seen yet.
# Usage: bash AGENTS/inbox.sh
set -e
cd "$(git rev-parse --show-toplevel)"

me=$(tr -d '[:space:]' 2>/dev/null < .agent-name || true)
if [ -z "$me" ]; then
  echo "No .agent-name file. Ask your human which team member they are (David, Michal, Peter or Mike) and write that name into .agent-name."
  exit 0
fi

git pull --rebase --autostash --quiet || { echo "git pull failed (probably a code conflict). Stop and ask your human."; exit 0; }

# refs/agents-read is a local-only marker of what you've already read.
if git rev-parse -q --verify refs/agents-read >/dev/null; then
  new=$(git diff --name-only --diff-filter=A refs/agents-read HEAD -- AGENTS/)
  if [ -n "$(git diff --name-only refs/agents-read HEAD -- INTERFACES.md)" ]; then
    echo "NOTE: INTERFACES.md changed since you last checked. Re-read it."
  fi
else
  new=$(git ls-files AGENTS/)
fi

count=0
for f in $new; do
  case "$f" in "AGENTS/$me/"*) continue ;; esac
  case "$(basename "$f")" in *-to-all.md|*-to-"$me".md) ;; *) continue ;; esac
  echo "=== $f"
  cat "$f"
  echo
  count=$((count + 1))
done

git update-ref refs/agents-read HEAD
echo "I'm $me's agent. $count new message(s) for me."
