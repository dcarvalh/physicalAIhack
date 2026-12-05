import json

import pytest
from common import build_train_cmd, dataset_camera_keys, rename_map


def train_options(policy, cameras=("overhead", "wrist", "side")):
    command = build_train_cmd(
        policy, "present_v1", "/data/present_v1", "/runs/test", 10, 2, 10, cameras=cameras
    )
    assert command[0] == "lerobot-train"
    return dict(option.partition("=")[::2] for option in command[1:])


def test_g05_uses_so101_checkpoint_and_station_joint_units():
    options = train_options("g05")
    assert options["--policy.path"] == "lerobot/g05_so101"
    assert options["--policy.runtime_system"] == "system1"
    assert options["--policy.use_language_recipe"] == "false"
    assert options["--policy.use_relative_actions"] == "false"
    assert options["--policy.use_stepwise_action_norm"] == "false"
    assert json.loads(options["--policy.joint_signs"]) == []
    assert json.loads(options["--policy.joint_offsets"]) == []
    assert json.loads(options["--rename_map"]) == {
        "observation.images.overhead": "observation.images.exterior",
        "observation.images.wrist": "observation.images.wrist_right",
    }


def test_g05_requires_the_two_checkpoint_views():
    with pytest.raises(ValueError, match="wrist"):
        train_options("g05", cameras=("overhead", "side"))


def test_nat_vla_initializes_pretrained_weights_with_dataset_features():
    options = train_options("nat_vla", cameras=("overhead",))
    assert options["--policy.type"] == "nat_vla"
    assert options["--policy.vlm"] == "ahad-j/nat-vla-450m"
    assert options["--policy.control_mode"] == "absolute joint pose"
    assert options["--policy.scheduler_decay_steps"] == "10"
    assert "--policy.path" not in options
    assert "--rename_map" not in options
    assert rename_map("nat_vla", ("overhead",)) == {}


def test_studio_dataset_keeps_camera_keys_and_uses_a_valid_repo_id():
    keys = dataset_camera_keys({
        "observation.images.overhead camera ": {},
        "observation.images.end effector cam": {},
    })
    cmd = build_train_cmd(
        "g05", "real-360-v01/place", "/data/real-360-v01/place", "/runs/test",
        10, 2, 10, cameras=list(keys), source_keys=keys,
    )
    assert "--dataset.repo_id=local/real-360-v01-place" in cmd
    rmap = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--rename_map="))
    assert json.loads(rmap) == {
        "observation.images.overhead camera ": "observation.images.exterior",
        "observation.images.end effector cam": "observation.images.wrist_right",
    }


def test_runner_passes_only_the_action_to_the_postprocessor(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    torch = pytest.importorskip("torch")
    from run_policy import infer

    utils = ModuleType("lerobot.policies.utils")
    utils.build_inference_frame = lambda observation, *args, **kwargs: observation
    utils.make_robot_action = lambda action, features: action
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    action = torch.zeros(1, 6)
    policy = SimpleNamespace(select_action=lambda frame: {"action": action, "prediction": {}})

    def post(value):
        assert value is action
        return value

    assert infer(policy, lambda frame: frame, post, {}, {}, "cpu", "pick up a brick") is action
