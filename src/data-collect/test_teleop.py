"""Check the operator keys with a fake leader and follower."""

import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import teleop


class TeleopTest(unittest.TestCase):
    def setUp(self):
        self.episode = Mock()
        keys = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        )
        self.leader = Mock(
            get_action=lambda: {name + ".pos": i for i, name in enumerate(keys)}
        )
        self.state = np.zeros(6)
        self.writes = []
        self.station = SimpleNamespace(
            read=lambda: (
                self.state.copy(),
                {"side_rgb": 1},
                {"frame": len(self.writes)},
            ),
            step_normalized=self.step,
        )

    def step(self, action):
        self.writes.append(action.copy())
        self.state = action.copy()

    def run_keys(self, keys):
        return teleop.collect(
            self.station,
            self.leader,
            self.episode,
            30,
            iter(keys).__next__,
            wait=lambda _: None,
        )

    def test_idle_and_inspection_skip_actions_and_frames(self):
        self.run_keys(["", "s", "i", "", "", "r", "", "f"])
        self.assertEqual(len(self.writes), 3)
        rows = [c.args for c in self.episode.add.call_args_list]
        self.assertEqual([r[0] for r in rows], ["pick", "place", "place"])
        np.testing.assert_equal(rows[0][1], np.zeros(6))
        np.testing.assert_equal(rows[0][2], [0, 1, 2, 3, 4, 5])
        self.assertEqual(rows[1][5], {"frame": 1})
        self.episode.finish.assert_called_once()

    def test_sim_window_can_refresh_while_waiting_for_the_operator(self):
        redraw = Mock()
        keys = iter(["", "s", "i", "", "r", "f"])
        teleop.collect(
            self.station,
            self.leader,
            self.episode,
            30,
            keys.__next__,
            wait=lambda _: None,
            idle=redraw,
        )
        self.assertEqual(redraw.call_count, 3)
        self.assertEqual(len(self.writes), 2)

    def test_operator_sees_the_selected_sim_colors_and_inspection_point(self):
        task = {
            "brick_color": "purple",
            "plate_color": "green",
            "inspection_camera": "side",
            "inspection_xyz": [0.25, -0.015, 0.084],
        }
        output = StringIO()
        with redirect_stdout(output):
            teleop.collect(
                self.station,
                self.leader,
                self.episode,
                30,
                iter(["s", "i", "r", "f"]).__next__,
                wait=lambda _: None,
                task=task,
            )
        self.assertIn("purple brick", output.getvalue())
        self.assertIn("green plate", output.getvalue())
        self.assertIn("side", output.getvalue())
        self.assertIn("0.084", output.getvalue())

    def test_cancel_drops_partial_episode(self):
        self.run_keys(["s", "x"])
        self.episode.abort.assert_called_once()
        self.episode.finish.assert_not_called()

    def test_camera_failure_stops_before_action(self):
        self.station.read = Mock(side_effect=RuntimeError("camera"))
        with self.assertRaisesRegex(RuntimeError, "camera"):
            self.run_keys(["s"])
        self.assertFalse(self.writes)
        self.episode.abort.assert_called_once()

    def test_step_returns_actual_limited_target(self):
        self.station.step_normalized = lambda _: np.full(6, 2.0)
        self.run_keys(["s", "i", "r", "f"])
        np.testing.assert_equal(self.episode.add.call_args.args[2], np.full(6, 2.0))

    def test_real_camera_pixels_and_depth_survive_capture_and_file_write(self):
        import h5py
        from record import Episode

        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        rgb[:, :, 0] = 220
        depth = np.full((4, 6), 500, dtype=np.uint16)
        frames = Mock()
        frames.get_color_frame.return_value.get_data.return_value = rgb
        frames.get_depth_frame.return_value.get_data.return_value = depth
        align = Mock()
        align.process.return_value = frames
        real = object.__new__(teleop.RealStation)
        real.output_size = (3, 2)
        real.wrist_size = (6, 4)
        real.wrist = Mock()
        real.wrist.async_read.return_value = rgb[:, :, ::-1]
        real.streams = {name: (Mock(), align, 0.001) for name in ("side", "overhead")}
        real.arm = Mock()
        real.arm.get_observation.return_value = self.leader.get_action()
        real.arm.send_action.side_effect = dict
        metadata = {
            "source": "real-teleop",
            "brick_color": "red",
            "plate_color": "green",
            "fps": 15,
        }
        with TemporaryDirectory() as output:
            path = teleop.collect(
                real,
                self.leader,
                Episode(output, metadata),
                15,
                iter(["s", "i", "r", "f"]).__next__,
                wait=lambda _: None,
            )
            with h5py.File(path) as capture:
                self.assertEqual(capture.attrs["pick_frames"], 1)
                self.assertEqual(capture["overhead_rgb"].shape, (2, 2, 3, 3))
                np.testing.assert_equal(capture["side_rgb"][0, 0, 0], [220, 0, 0])
                self.assertEqual(capture["wrist_rgb"].shape, (2, 4, 6, 3))
                np.testing.assert_equal(capture["wrist_rgb"][1, 0, 0], [0, 0, 220])
                for name in ("side_depth", "overhead_depth"):
                    np.testing.assert_allclose(capture[name][:], 0.5)
                    self.assertEqual(capture[name].shape, (2, 2, 3))

    def test_intrinsics_describe_native_and_saved_aligned_depth(self):
        intr = SimpleNamespace(
            width=640,
            height=480,
            fx=500.0,
            fy=510.0,
            ppx=319.5,
            ppy=239.5,
            model="brown",
            coeffs=[0.0, 0.1, 0.0, 0.0, 0.0],
        )
        calibration = teleop.camera_calibration(intr, (160, 120), "423", 0.001)
        self.assertEqual(calibration["serial"], "423")
        self.assertEqual(calibration["native"]["fx"], 500.0)
        self.assertEqual(calibration["output"]["fx"], 125.0)
        self.assertEqual(calibration["output"]["cy"], 59.5)
        self.assertEqual(
            calibration["distortion_coefficients"], [0.0, 0.1, 0.0, 0.0, 0.0]
        )

    def test_mismatch_disconnects_and_does_not_change_calibration(self):
        device = Mock(
            is_connected=True, is_calibrated=False, calibration={"shoulder_pan": 1}
        )
        with self.assertRaises(RuntimeError), ExitStack() as stack:
            teleop.connect_calibrated(stack, device)
        device.connect.assert_called_once_with(calibrate=False)
        device.disconnect.assert_called_once()
        device.calibrate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
