"""Check the arm calibration and trajectories with CPU calculations."""

import itertools

import numpy as np
import pytest


def test_gripper_frame_matches_usd_at_zero():
    import planner

    origin, axes = planner.gripper_pose(np.zeros(6))
    # World transform of /so101_new_calib/gripper in the workshop USD.
    np.testing.assert_allclose(origin, [0.2774733, 0.02061525, 0.26685205], atol=5e-6)
    np.testing.assert_allclose(axes, [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=2e-5)


@pytest.mark.parametrize("size", [(0.0318, 0.0318, 0.02375), (0.0158, 0.0318, 0.0429)])
def test_pick_inspect_and_release(size):
    import planner

    pick = np.array([0.23, -0.035, size[2] / 2])
    inspection = np.array([0.25, -0.015, 0.084])
    drop = np.array([0.19, 0.15, 0.006 + size[2] / 2])
    seq = list(planner.plan(pick, 0.15, size, inspection, drop, planner.HOME))
    assert [stage for stage, _ in itertools.groupby(seq, lambda entry: entry[0])] == [
        "pick",
        "place",
    ]
    q_pick, q_place = (
        np.array([q for stage, q in seq if stage == name]) for name in ("pick", "place")
    )
    assert (
        np.max(np.abs(np.diff(np.vstack((planner.HOME, q_pick, q_place)), axis=0)))
        < 0.23
    )
    assert q_pick[-1, 5] < q_place[-1, 5] - 0.2
    # Fixed finger inner face is at local X = -7.9 mm. The tip extends to Z = -104.4 mm.
    grasp_point = [size[0] / 2 - 0.0079, 0, -0.097]

    def center(q):
        origin, axes = planner.gripper_pose(q)
        return origin + axes @ grasp_point

    np.testing.assert_allclose(center(q_pick[-1]), inspection, atol=0.001)
    assert (
        min(np.linalg.norm(center(q) - pick) for q in q_pick if q[5] == q_pick[-1, 5])
        < 0.001
    )
    assert (
        min(np.linalg.norm(center(q) - drop) for q in q_place if q[5] == q_place[-1, 5])
        < 0.002
    )
    assert center(q_place[-1])[2] > drop[2] + 0.035


def test_unreachable_drop_is_rejected_before_motion():
    import planner

    with pytest.raises(ValueError):
        iter(
            planner.plan(
                [0.23, 0, 0.012],
                0,
                [0.0318, 0.0318, 0.02375],
                [0.25, 0, 0.08],
                [1, 0, 0.02],
                planner.HOME,
            )
        ).__next__()


def test_side_plate_has_reachable_clearance_for_tall_brick():
    import planner

    frames = planner.plan(
        [0.235, -0.032, 0.02145],
        np.pi / 2,
        [0.0158, 0.0318, 0.0429],
        [0.25, -0.015, 0.084],
        [0.20, -0.185, 0.02745],
        planner.HOME,
    )
    origin, axes = planner.gripper_pose(frames[-1][1])
    tip = origin + axes @ [0, 0, -0.1044]
    assert tip[2] > 0.006 + 0.0429


def test_arm_presents_brick_near_the_station_camera():
    import planner

    inspection = [0.271, 0.240, 0.134]
    frames = planner.plan(
        [0.218, 0.065, 0.011875], np.pi / 2, [0.0318, 0.0318, 0.02375],
        inspection, [0.233, -0.141, 0.017875], planner.HOME,
    )
    q = [q for stage, q in frames if stage == "pick"][-1]
    origin, axes = planner.gripper_pose(q)
    np.testing.assert_allclose(origin + axes @ [0.008, 0, -0.097], inspection, atol=1e-6)


def test_gripper_axes_match_usd_at_bent_pose():
    import planner

    # These values come from the parent and child joint frames in the USD.
    origin, axes = planner.gripper_pose(np.deg2rad([-13, 17, -23, 54, 49, 0]))
    np.testing.assert_allclose(origin, [0.28092185, 0.08013933, 0.22241300], atol=5e-6)
    np.testing.assert_allclose(
        axes,
        [
            [0.30526742, -0.69406745, -0.65198326],
            [0.84504316, 0.51307214, -0.15052921],
            [0.43899187, -0.50500232, 0.74314116],
        ],
        atol=2e-5,
    )


def test_narrow_brick_approach_clears_plate_rim():
    from planner import HOME, plan

    frames = plan(
        [0.232, -0.048, 0.02145],
        1.519,
        [0.0158, 0.0318, 0.0429],
        [0.25, -0.015, 0.084],
        [0.199, -0.180, 0.02745],
        HOME,
    )
    # The open jaw passed over the plate rim at this stage on the narrow brick.
    last_open = round(1.10 * 15) + round(0.65 * 15) - 1
    assert 0.18 < frames[last_open][1][-1] <= 0.30


@pytest.mark.parametrize("roll", [0, 90, 180, 270])
def test_grasp_uses_settled_face_and_world_heading(roll):
    from planner import grasp_geometry
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("z", 37, degrees=True) * Rotation.from_euler("x", roll, degrees=True)
    yaw, size = grasp_geometry(np.roll(rotation.as_quat(), 1), [0.016, 0.032, 0.043])
    np.testing.assert_allclose(yaw, np.deg2rad(37))
    np.testing.assert_allclose(size, [0.016, 0.043, 0.032] if roll % 180 else [0.016, 0.032, 0.043])


def test_continuous_planner_replaces_rejected_scenes(monkeypatch):
    from argparse import Namespace
    import collect

    events = []

    class Station:
        def __init__(self, args):
            events.append(("start", args.seed, args.envs))

        def reset(self, args):
            events.append(("reset", args.seed, args.envs))

    results = iter([1, 2, 1])
    monkeypatch.setattr(collect, "run_planner", lambda station, args: next(results))
    collect.collect_planner_episodes(Namespace(seed=7, envs=2, episodes=4), Station)
    assert events == [
        ("start", 7, 2), ("reset", 9, 2), ("reset", 11, 1),
    ]


@pytest.mark.parametrize("target_error,other_error,success", [
    (0.015, 0.011, True), (0.017, 0.0, False), (0.0, 0.013, False),
])
def test_pick_capture_checks_the_last_observation(tmp_path, target_error, other_error, success):
    import json
    import h5py
    from collect import options, run_planner
    from planner import HOME, plan
    from so101_joints import normalized

    pick = [0.23, -0.035, 0.012]
    goal = np.array([0.25, -0.015, 0.084])
    size = [0.0318, 0.0318, 0.02375]
    args = options(["planner", "--output", str(tmp_path), "--fps", "1",
                    "--episodes", "1", "--gripper-wrench", "--no-calibration"])
    assert args.task == "pick"
    frames = plan(pick, 0, size, goal, None, HOME, task="pick", fps=args.fps)
    assert all(stage == "pick" for stage, _ in frames)

    class Station:
        actuator_profile = {}
        elapsed_ticks = 0
        steps = 0
        q = HOME[None, :].copy()
        layouts = [{
            "settled": True, "inspection_xyz": goal.tolist(),
            "bricks": [{"size": size, "color": "red"}],
            "plates": [{"drop_xy": [8, 8], "color": "green"}],
        }]

        def plan_gripper_wrench(self, i, frames):
            self.layouts[i]["gripper_wrench"] = {"frames": frames}

        def joints(self):
            return self.q.copy()

        def truth(self, i):
            terminal = self.steps == len(frames)
            pos = goal + [target_error, 0, 0] if terminal else pick
            return {"brick_xyz_wxyz": np.array([*pos, 1, 0, 0, 0]),
                    "other_bricks_xyz_wxyz": np.array([[other_error * terminal, 0, 0, 1, 0, 0, 0]])}

        def read(self, i):
            pixel = np.full((1, 1, 3), self.steps, dtype=np.uint8)
            return normalized(self.q[i]), {"overhead_rgb": pixel, "wrist_rgb": pixel}, self.truth(i)

        def step(self, targets):
            self.q = targets.copy()
            self.steps += 1
            self.elapsed_ticks += args.physics_hz

    sim = Station()
    assert run_planner(sim, args) == int(success)
    assert sim.steps == len(frames)
    assert not list(tmp_path.glob("*.partial"))
    files = list(tmp_path.glob("*.h5"))
    assert len(files) == int(success)
    if success:
        with h5py.File(files[0]) as data:
            metadata = json.loads(data.attrs["metadata"])
            assert metadata["task"] == "pick"
            assert metadata["station"]["gripper_wrench"]["frames"] == len(frames)
            assert data.attrs["pick_frames"] == len(frames) + 1 == len(data["action"])
            assert data["wrist_rgb"][-1, 0, 0, 0] == len(frames)
            np.testing.assert_array_equal(data["action"][-1], data["action"][-2])
            np.testing.assert_allclose(data[f"truth/{len(frames)}/brick_xyz_wxyz"][:3],
                                       goal + [target_error, 0, 0])


def test_randomized_planner_wrench_can_be_disabled_for_evaluation(tmp_path):
    from collect import options

    base = ["planner", "--output", str(tmp_path), "--no-calibration"]
    assert not options(base).gripper_wrench
    assert options([*base, "--domain-randomization"]).gripper_wrench
    assert not options([*base, "--domain-randomization", "--no-gripper-wrench"]).gripper_wrench
