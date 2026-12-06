"""How much does the arm jitter after a lift? Reads a sort run's per-tick pick logs (runs/sort/<run>/ticks/t*_pick.csv,
written by sort_cycle.run_model) to set the pick judge's stillness rule from data (6 Dec).

  python3 src/vla/pick_jitter.py runs/sort/<run>            # one run
  python3 src/vla/pick_jitter.py runs/sort/<run> --window 0.5

Per try: when the judge first saw the lift ("lifted: ..."), when the try ended and how (GOOD / timeout), the gripper
reading, and, from the lift to the end, the per-joint range (max - min) in every sliding window of --window seconds:
median and max over the windows. The judge today needs ALL six joints within 1.0 over 1.0 s.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def load(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        r["t"] = float(r["t_s"])
        r["q"] = [float(r[f"s_{j}"]) for j in JOINTS]
    return rows


def windows(rows: list[dict], win_s: float) -> list[list[float]]:
    """Per-joint range in each window that starts at a tick and spans win_s (only full windows)."""
    out, j = [], 0
    for i, r in enumerate(rows):
        while j < len(rows) and rows[j]["t"] - r["t"] < win_s:
            j += 1
        if j >= len(rows) or rows[j - 1]["t"] - r["t"] < 0.9 * win_s:
            break
        seg = [x["q"] for x in rows[i:j]]
        out.append([max(c) - min(c) for c in zip(*seg)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--window", type=float, default=1.0, help="stillness window, seconds (judge today: 1.0)")
    a = ap.parse_args()
    files = sorted((a.run / "ticks").glob("t*_pick.csv"))
    if not files:
        sys.exit(f"no {a.run}/ticks/t*_pick.csv (runs before 6 Dec ~11:45 have no tick logs)")
    short = ["pan", "lift", "elbow", "wflex", "roll", "grip"]
    print(f"window {a.window} s; per joint: median / max range over the windows after the lift")
    print(f"{'try':8} {'end':28} {'grip':>5} {'lift@':>6} {'end@':>6} {'after':>6}  " + "  ".join(f"{s:>11}" for s in short))
    for f in files:
        rows = load(f)
        end = rows[-1]
        lift = next((r for r in rows if r["status"].startswith("lifted")), None)
        head = f"{f.stem:8} {end['status'][:28]:28} {end['q'][5]:5.1f} "
        if lift is None:
            first = next((r["status"] for r in rows if r["status"] not in ("closing", "gripper open")), rows[-1]["status"])
            print(head + f"{'-':>6} {end['t']:6.1f} {'-':>6}  never lifted (judge: {first})")
            continue
        after = [r for r in rows if r["t"] >= lift["t"]]
        w = windows(after, a.window)
        if not w:
            print(head + f"{lift['t']:6.1f} {end['t']:6.1f} {end['t'] - lift['t']:6.1f}  (less than one window after the lift)")
            continue
        cols = []
        for k in range(6):
            v = sorted(x[k] for x in w)
            cols.append(f"{v[len(v) // 2]:5.1f}/{v[-1]:5.1f}")
        print(head + f"{lift['t']:6.1f} {end['t']:6.1f} {end['t'] - lift['t']:6.1f}  " + "  ".join(f"{c:>11}" for c in cols))


if __name__ == "__main__":
    main()
