"""Exercise the timestamp and file contract between the station and sim machine."""

import json
import unittest
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sage_compare
import sage_record
from sage_data import run_directory
from sage_record import angles, capture, save_capture
from so101_joints import JOINTS, LIMITS


class SagePipelineTest(unittest.TestCase):
    def test_stable_ports_follow_usb_serials_when_tty_numbers_swap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            leader = root / "usb-Leader_5C93149332-if00"
            follower = root / "usb-Follower_5B8E115559-if00"
            tty0, tty1 = root / "ttyACM0", root / "ttyACM1"
            for node in (tty0, tty1):
                node.touch()
            leader.symlink_to(tty1)
            follower.symlink_to(tty0)
            self.assertEqual(
                sage_record.stable_ports(root),
                {"leader": str(leader), "follower": str(follower)},
            )
            (root / "usb-Other_5C931493321-if00").symlink_to(tty0)
            leader.unlink()
            with self.assertRaisesRegex(ValueError, "leader with USB serial 5C93149332"):
                sage_record.stable_ports(root)

    def test_stable_station_passes_checked_in_calibrations_to_lerobot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ports = {"leader": "/dev/ttyACM1", "follower": "/dev/ttyACM0"}
            args = [
                "sage_record.py", "--stable-station", "--output", str(root),
                "--run", "station",
            ]
            opened = {}

            def make_arm(role, port, device_id, calibration_dir, **settings):
                self.assertEqual(port, ports[role])
                self.assertEqual(device_id, role)
                expected = sage_record.STABLE_CALIBRATIONS / f"so101_{role}.json"
                actual = calibration_dir / f"{device_id}.json"
                self.assertEqual(actual.read_bytes(), expected.read_bytes())
                opened[role] = actual
                return SimpleNamespace(config=SimpleNamespace())

            samples = ([0.001, 0.021], np.zeros((2, 6)), [0, 0.02, 0.04],
                       np.zeros((3, 6)), np.zeros((3, 6)))
            with (
                patch("sys.argv", args),
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", return_value="CONNECT"),
                patch.object(sage_record, "stable_ports", return_value=ports),
                patch.object(sage_record, "terminal_keys", return_value=nullcontext()),
                patch.object(sage_record, "make_arm", side_effect=make_arm),
                patch.object(sage_record, "connect_calibrated", side_effect=lambda stack, arm: arm),
                patch.object(sage_record, "capture", return_value=samples),
                patch.object(sage_record, "version", return_value="test"),
                redirect_stdout(StringIO()),
            ):
                sage_record.main()

            self.assertEqual(list(opened), ["leader", "follower"])
            self.assertFalse(any(path.exists() for path in opened.values()))
            saved = root / "real" / "so101" / "custom" / "station" / "capture.json"
            info = json.loads(saved.read_text())["stable_station"]
            for role, serial in sage_record.STABLE_SERIALS.items():
                contents = (sage_record.STABLE_CALIBRATIONS / f"so101_{role}.json").read_bytes()
                self.assertEqual(info[role], {
                    "usb_serial": serial, "calibration_sha256": sha256(contents).hexdigest()
                })

    def test_capture_targets_round_trip_and_candidate_score(self):
        now = 0.0
        applied = 0.0

        def wait(delay):
            nonlocal now
            now += delay

        def observe():
            wait(0.002)
            return dict.fromkeys(JOINTS, applied)

        def send(action):
            nonlocal applied
            wait(0.003)
            applied = min(action[JOINTS[0]], 1.0)
            return dict.fromkeys(JOINTS, applied)

        leader = SimpleNamespace(get_action=lambda: dict.fromkeys(JOINTS, 2.0))
        follower = SimpleNamespace(
            get_observation=observe,
            send_action=send,
            bus=SimpleNamespace(sync_read=lambda *a, **kw: {
                name.removesuffix(".pos"): 0 for name in JOINTS
            }),
        )
        with redirect_stdout(StringIO()):
            samples = capture(
                leader, follower, iter(["s", "", "", "f"]).__next__,
                hz=50, duration=5, clock=lambda: now, wait=wait,
            )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            with run_directory(real) as staging:
                save_capture(staging, samples, LIMITS, {})
            loaded = sage_compare.load_capture(real)
            control_time, targets, state_time, positions, provenance = loaded
            np.testing.assert_allclose(control_time, [0.003, 0.023])
            np.testing.assert_allclose(state_time, [0, 0.02, 0.04])
            np.testing.assert_allclose(targets[0], angles(np.ones(6), LIMITS))
            schedule = sage_compare.held_targets(
                np.array([0, 0.003, 0.02, 0.023]), control_time, targets, positions[0]
            )
            np.testing.assert_allclose(schedule[0], positions[0])
            np.testing.assert_allclose(schedule[1:], np.repeat(targets[:1], 3, axis=0))
            self.assertIn("control.csv", provenance["sha256"])

            simulated = positions.copy()
            simulated[1:, 3] += 0.3
            candidate_file = root / "candidate.json"
            candidate_file.write_text('{"Wrist_Pitch": {"damping": 0.65}}')
            candidate = sage_compare.load_candidate(candidate_file)
            args = SimpleNamespace(physics_hz=240, device="cpu", score_joint=["Wrist_Pitch"])
            trial = root / "trial"
            with patch.object(sage_compare, "simulate", return_value=(
                state_time, targets, simulated, candidate
            )):
                with run_directory(trial) as staging:
                    sage_compare.evaluate(args, candidate, loaded, staging)

            result = json.loads((trial / "metrics.json").read_text())
            self.assertAlmostEqual(result["score_rmse_rad"], np.sqrt(0.06))
            self.assertAlmostEqual(result["per_joint"]["Wrist_Pitch"]["peak_abs_error_rad"], 0.3)
            self.assertEqual(result["per_joint"]["Rotation"]["rmse_rad"], 0.0)
            self.assertEqual(result["simulation"]["actuator_overrides"], candidate)
            self.assertTrue((trial / "traces.csv").is_file())
            with self.assertRaises(FileExistsError):
                with run_directory(trial):
                    pass

    def test_failed_trial_leaves_no_published_result(self):
        with TemporaryDirectory() as tmp:
            trial = Path(tmp) / "trial"
            with self.assertRaisesRegex(RuntimeError, "simulation failed"):
                with run_directory(trial) as staging:
                    (staging / "traces.csv").touch()
                    raise RuntimeError("simulation failed")
            self.assertFalse(trial.exists())
            self.assertEqual(list(trial.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
