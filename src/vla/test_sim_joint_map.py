import numpy as np
import pytest

from sim_policy import SimJointMap

JOINTS = [joint + ".pos" for joint in (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)]
SCALE = [.95115926, 1.02017937, .97794118, .93967391, .94619184, 1.14961807]
OFFSET = [-.99439377, -7.17186099, .27794118, 1.28586957, 1.61976215, -3.26544462]


def metadata(**updates):
    return {"sim_joint_map": {"format_version": 1, "joints": JOINTS,
                              "scale": SCALE, "offset": OFFSET} | updates}


def test_home_pose_in_both_coordinate_systems():
    mapping = SimJointMap(metadata(), JOINTS)
    home_deg = np.rad2deg([0, -.15, .15, .5, 0, .5])
    low = np.array([-110, -100, -100, -95, -160, -10])
    high = np.array([110, 100, 90, 95, 160, 100])
    sim = (home_deg - low) / (high - low) * [200, 200, 200, 200, 200, 100] - [100, 100, 100, 100, 100, 0]
    policy = mapping.policy_state(sim)
    np.testing.assert_allclose(policy, [-.9944, -15.9397, 14.2721, 29.6224, 1.6198, 37.1257], atol=.0001)
    np.testing.assert_allclose(mapping.sim_action(policy), sim, atol=1e-10)


def test_missing_map_and_joint_limits():
    identity = SimJointMap({}, JOINTS)
    x = [-11, -22, 33, 44, -55, 66]
    np.testing.assert_array_equal(identity.sim_action(x), x)
    np.testing.assert_array_equal(identity.policy_state(x), x)
    mapping = SimJointMap(metadata(), JOINTS)
    np.testing.assert_equal(mapping.policy_state([-100] * 6)[5], 0)
    np.testing.assert_equal(mapping.sim_action([100] * 6)[4], 100)


@pytest.mark.parametrize("changes", [
    {"format_version": 2}, {"joints": JOINTS[::-1]}, {"scale": [0] * 6},
    {"scale": [float("inf")] * 6}, {"offset": [0] * 5}, {"offset": ["0"] * 6},
])
def test_bad_map(changes):
    with pytest.raises(ValueError):
        SimJointMap(metadata(**changes), JOINTS)
