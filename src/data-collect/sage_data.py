"""Read and write SAGE motion files and publish complete run directories."""

import csv
import json
import tempfile
from ast import literal_eval
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np
from so101_joints import JOINT_NAMES

CONTROL_HEADER = ("type", "timestamp", "positions")
STATE_HEADER = (*CONTROL_HEADER, "velocities", "torques")


@contextmanager
def run_directory(path):
    if path.exists():
        raise FileExistsError(f"Choose a new run directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sage-", dir=path.parent) as tmp:
        staging = Path(tmp)
        yield staging
        if path.exists():
            raise FileExistsError(f"Choose a new run directory: {path}")
        staging.rename(path)


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_sage_logs(path, time, targets, state_time, positions, velocities, torques):
    (path / "joint_list.txt").write_text("\n".join(JOINT_NAMES) + "\n")
    write_csv(
        path / "control.csv",
        CONTROL_HEADER,
        (("CONTROL", t, q.tolist()) for t, q in zip(time, targets, strict=True)),
    )
    write_csv(
        path / "state_motor.csv",
        STATE_HEADER,
        (
            ("STATE_MOTOR", t, q.tolist(), dq.tolist(), torque.tolist())
            for t, q, dq, torque in zip(
                state_time, positions, velocities, torques, strict=True
            )
        ),
    )


def read_positions(path):
    # Hash the same bytes used for the comparison, including the original timestamps.
    contents = path.read_bytes()
    rows = list(csv.DictReader(contents.decode().splitlines()))
    try:
        times = np.array([float(row["timestamp"]) for row in rows]) / 1e6
        positions = np.array([literal_eval(row["positions"]) for row in rows], dtype=float)
    except (KeyError, SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid SAGE position samples in {path}") from error
    if (
        len(times) < 2
        or positions.shape != (len(times), len(JOINT_NAMES))
        or not np.isfinite(positions).all()
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError(f"Expected increasing times and six finite joint positions in {path}")
    return times, positions, sha256(contents).hexdigest()
