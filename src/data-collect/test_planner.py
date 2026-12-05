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
    from types import ModuleType, SimpleNamespace
    import sys
    import collect

    events = []

    class Station:
        def __init__(self, args):
            events.append(("start", args.seed, args.envs))

        def release_scene(self):
            events.append("release")

    def new_stage():
        events.append("new stage")
        return True

    omni = ModuleType("omni")
    omni.usd = ModuleType("omni.usd")
    omni.usd.get_context = lambda: SimpleNamespace(new_stage=new_stage)
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni.usd)
    results = iter([1, 2, 1])
    monkeypatch.setattr(collect, "run_planner", lambda station, args: next(results))
    collect.collect_planner_episodes(Namespace(seed=7, envs=2, episodes=4), Station)
    assert events == [
        ("start", 7, 2), "release", "new stage",
        ("start", 9, 2), "release", "new stage",
        ("start", 11, 1),
    ]
