import json
from types import SimpleNamespace

import pytest
from actuator_profile import DEFAULT_PROFILE, configure_actuators, load_profile
from collect import options


def arm():
    return SimpleNamespace(actuators={
        name: SimpleNamespace(joint_names_expr=[name], stiffness=k, damping=0.1)
        for name, k in [('Rotation', 55), ('Jaw', 4)]
    })


def test_default_fit_and_rates(tmp_path):
    args = options(['planner', '--output', str(tmp_path), '--physics-hz', '200', '--fps', '50'])
    assert args.actuators == DEFAULT_PROFILE
    cfg = arm()
    result = configure_actuators(cfg, args.actuator_profile)
    assert result['Rotation'] == {'damping': pytest.approx(8.085)}
    assert cfg.actuators['Jaw'].damping == pytest.approx(.588)
    assert cfg.actuators['Jaw'].velocity_limit_sim == pytest.approx(1.23666667)


def test_sage_override(tmp_path):
    path = tmp_path / 'candidate.json'
    data = {'Rotation': {'stiffness': 24.0, 'effort_limit_sim': 7.0}}
    path.write_text(json.dumps(data))
    profile = load_profile(path)
    cfg = arm()
    assert configure_actuators(cfg, profile) == data
    assert cfg.actuators['Rotation'].stiffness == 24.0
    assert cfg.actuators['Jaw'].damping == 0.1


def test_bad_ratio(tmp_path):
    path = tmp_path / 'bad.toml'
    path.write_text('damping_over_stiffness_s = nan\njaw_speed_limit_rad_s = 1.0\n')
    with pytest.raises(ValueError, match='damping_over_stiffness_s'):
        load_profile(path)
