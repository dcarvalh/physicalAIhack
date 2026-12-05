"""Load a compact SO-101 fit or a SAGE per-joint actuator file."""

import math
import tomllib
from pathlib import Path

from sage_compare import ACTUATOR_FIELDS, load_candidate

DEFAULT_PROFILE = Path(__file__).with_name("actuators.toml")


def load_profile(path):
    if path.suffix == ".json":
        return {"actuators": load_candidate(path)}
    with path.open("rb") as stream:
        params = tomllib.load(stream)
    if set(params) != {"damping_over_stiffness_s", "jaw_speed_limit_rad_s"}:
        raise ValueError("Set damping_over_stiffness_s and jaw_speed_limit_rad_s in the TOML file.")
    for key, value in params.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number.")
    return {"parameters": params}


def configure_actuators(cfg, profile):
    """Apply the profile to a private arm config. Return the resolved overrides."""
    params = profile.get("parameters")
    overrides = {}
    for drive in cfg.actuators.values():
        name, = drive.joint_names_expr
        if params is None:
            settings = profile["actuators"].get(name, {})
        else:
            settings = {"damping": drive.stiffness * params["damping_over_stiffness_s"]}
            if name == "Jaw":
                settings["velocity_limit_sim"] = params["jaw_speed_limit_rad_s"]
        for field, value in settings.items():
            setattr(drive, field, value)
        if settings:
            overrides[name] = settings
    return overrides


def verify_actuators(robot, joint_ids, joint_names, overrides):
    """Check every environment against the settings that PhysX loaded."""
    import torch

    for joint_id, name in zip(joint_ids, joint_names, strict=True):
        for field, value in overrides.get(name, {}).items():
            actual = getattr(robot.data, ACTUATOR_FIELDS[field])[:, joint_id]
            if not torch.allclose(actual, torch.full_like(actual, value)):
                raise RuntimeError(f"PhysX did not apply {name}.{field} = {value}.")
