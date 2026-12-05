"""Exercise the timestamp and file contract between the station and sim machine."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sage_compare
from sage_data import run_directory
from sage_record import angles, capture, save_capture
from so101_joints import JOINTS, LIMITS


class SagePipelineTest(unittest.TestCase):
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
