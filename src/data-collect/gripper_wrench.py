"""Plan and apply short wrist or gripper loads during simulated demonstrations."""

from math import ceil, floor

import numpy as np
import torch


def sample_vector(rng, low, high):
    direction = rng.standard_normal(3)
    return (direction * (rng.uniform(low, high) / np.linalg.norm(direction))).tolist()


PROFILE_LINK = {"wrist": "wrist", "gripper-v03": "gripper"}


def transverse_force(rng):
    # Wrist_Roll is at (0, -0.0611, 0.0181) m in the wrist link frame.
    axis = np.array([0, -0.0611, 0.0181])
    axis /= np.linalg.norm(axis)
    lateral = np.cross(axis, [1., 0., 0.])
    angle = rng.uniform(0, 2 * np.pi)
    direction = np.cos(angle) * np.array([1., 0., 0.]) + np.sin(angle) * lateral
    return (direction * rng.uniform(9, 30)).tolist()


def pulse_schedule(seed, frames, fps, physics_hz, profile="wrist"):
    """Use physics ticks measured from the first recorded observation."""
    link = PROFILE_LINK[profile]
    rng = np.random.default_rng([seed, 719])
    ticks = (frames * physics_hz + fps // 2) // fps
    first, interval = ((.3, .7), (.8, 1.4)) if profile == "wrist" else ((1, 2), (2, 3))
    start = round(rng.uniform(*first) * physics_hz)
    pulses = []
    while start < ticks:
        if profile == "wrist":
            duration = int(rng.integers(ceil(.22 * physics_hz), floor(.40 * physics_hz) + 1))
            if start + duration > ticks:
                break
            force = transverse_force(rng)
            torque = sample_vector(rng, .18, .90)
        else:
            duration = max(1, round(rng.uniform(.10, .22) * physics_hz))
            force = sample_vector(rng, .15, .50)
            torque = sample_vector(rng, .003, .015)
        pulses.append({
            "start_tick": start, "stop_tick_exclusive": min(ticks, start + duration),
            "force_n": force,
            "torque_nm": torque,
        })
        start += max(1, round(rng.uniform(*interval) * physics_hz))
    return {"link": link, "frame": "link", "point": "link_origin",
            "physics_hz": physics_hz, "pulses": pulses}


class GripperWrenches:
    def __init__(self, arm, link_index, rows):
        self.arm, self.link_index, self.rows = arm, link_index, rows
        self.forces = torch.zeros((arm.count, arm.max_links, 3), device=rows.device, dtype=torch.float32)
        self.torques = torch.zeros_like(self.forces)
        self.events = {}
        self.active = set()

    def schedule(self, env, plan):
        for pulse in plan["pulses"]:
            values = torch.tensor([pulse["force_n"], pulse["torque_nm"]],
                                  dtype=torch.float32, device=self.forces.device)
            self.events.setdefault(pulse["start_tick"], []).append((env, values))
            self.events.setdefault(pulse["stop_tick_exclusive"], []).append((env, None))

    def apply_tick(self, tick):
        for env, values in self.events.pop(tick, ()):
            if values is None:
                self.forces[env, self.link_index].zero_()
                self.torques[env, self.link_index].zero_()
                self.active.remove(env)
            else:
                self.forces[env, self.link_index] = values[0]
                self.torques[env, self.link_index] = values[1]
                self.active.add(env)
        if self.active:
            # PhysX consumes each external load in one physics step.
            self.arm.apply_forces_and_torques_at_position(
                self.forces, self.torques, None, self.rows, False
            )
