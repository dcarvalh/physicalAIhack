"""Run a LeRobot checkpoint in a separate process for simulator evaluation.

Use the Python environment that matches the checkpoint. Each request starts
with one JSON line. A step request also contains one packed RGB image per
camera, in the order given by the ready reply. All replies are JSON lines.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from common import CAMERAS, DEFAULT_SIZE, read_meta, resize_frame


class SimJointMap:
    """Convert between simulator units and the units used to train the checkpoint."""

    lower = np.array([-100] * 5 + [0], dtype=np.float64)
    upper = np.full(6, 100, dtype=np.float64)

    def __init__(self, metadata, joints):
        self.scale = np.ones(6)
        self.offset = np.zeros(6)
        if "sim_joint_map" not in metadata:
            return
        spec = metadata["sim_joint_map"]
        if not isinstance(spec, dict) or type(spec.get("format_version")) is not int or spec["format_version"] != 1:
            raise ValueError("Expected sim_joint_map format_version 1.")
        if spec.get("joints") != joints:
            raise ValueError("The sim_joint_map joints must match the six station action names in order.")
        for field in ("scale", "offset"):
            values = np.asarray(spec.get(field))
            if values.shape != (6,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
                raise ValueError(f"sim_joint_map {field} must have six finite numeric values.")
            setattr(self, field, values.astype(np.float64))
        if (self.scale == 0).any():
            raise ValueError("Each sim_joint_map scale must be nonzero.")

    def policy_state(self, state):
        state = np.clip(state, self.lower, self.upper)
        return np.clip(state * self.scale + self.offset, self.lower, self.upper)

    def sim_action(self, action):
        if not np.isfinite(action).all():
            raise ValueError("The policy returned a nonfinite joint target.")
        action = np.clip(action, self.lower, self.upper)
        return np.clip((action - self.offset) / self.scale, self.lower, self.upper)


def reply(stream, message):
    stream.write(json.dumps(message, allow_nan=False).encode() + b"\n")
    stream.flush()


def image_size(value):
    if (len(value) != 2 or any(type(n) is not int or n < 1 for n in value)
            or value[0] * value[1] > 16_777_216):
        raise ValueError("Expected a positive image width and height, up to 16 megapixels.")
    return tuple(value)


def serve(source, output, cameras, size, default_task, reset, predict):
    reply(output, {"ready": True, "cameras": cameras, "size": size})
    task = default_task
    for line in source:
        request = json.loads(line)
        if request["op"] == "reset":
            task = request.get("task") or default_task
            if "{brick_color}" in task:
                task = task.replace("{brick_color}", request["brick_color"])
            reset(request.get("seed"))
            reply(output, {"ok": True})
        elif request["op"] == "step":
            width, height = image_size(request["size"])
            state = np.asarray(request["state"], dtype=np.float32)
            if state.shape != (6,) or not np.isfinite(state).all():
                raise ValueError("The state must contain six finite normalized joint positions.")
            images = {}
            nbytes = width * height * 3
            for name in cameras:
                data = source.read(nbytes)
                if len(data) != nbytes:
                    raise EOFError(f"Incomplete RGB frame for {name}.")
                pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                # The LeRobot image processor can use a writable torch tensor view.
                images[name] = resize_frame(pixels, size).copy()
            action = np.asarray(predict(state, images, task), dtype=np.float32)
            if action.shape != (6,) or not np.isfinite(action).all():
                raise ValueError("The policy must return six finite normalized joint targets.")
            reply(output, {"action": action.tolist()})
        else:
            raise ValueError(f"Unknown operation {request['op']!r}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--task", help="Pick instruction. Use {brick_color} for the episode color.")
    parser.add_argument("--n-action-steps", type=int, default=0)
    args = parser.parse_args()
    # Reserve the original stdout for replies. Send Python and native loader logs to stderr.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    import torch
    from run_policy import JOINTS, ds_features, infer, load_policy, pick_device

    model = args.model.expanduser().resolve()
    try:
        meta = read_meta(model)
    except FileNotFoundError:
        # Modal writes a sibling metadata file at launch, before the final metadata copy.
        if model.parent.parent.name != "checkpoints":
            raise
        run = model.parent.parent.parent
        meta = json.loads(run.with_name(run.name + ".vla_meta.json").read_text())
    cameras = meta["cameras"]
    if not cameras or len(set(cameras)) != len(cameras) or set(cameras) - set(CAMERAS):
        raise ValueError(f"Invalid station cameras in checkpoint metadata: {cameras!r}")
    size = image_size(meta.get("size") or DEFAULT_SIZE)
    task = args.task or (meta.get("tasks") or ["pick up a brick"])[0]
    features = ds_features(cameras, size)
    device = pick_device(args.device)
    joints = [f"{name}.pos" for name in JOINTS]
    joint_map = SimJointMap(meta, joints)
    policy, pre, post = load_policy(model, device, meta.get("rename_map") or {}, args.n_action_steps)

    def reset(seed):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
        policy.reset()
        pre.reset()
        post.reset()

    def predict(state, images, instruction):
        policy_state = joint_map.policy_state(state)
        observation = dict(zip(joints, map(float, policy_state), strict=True)) | images
        action = infer(policy, pre, post, observation, features, device, instruction)
        return joint_map.sim_action([action[name] for name in joints])

    reset(None)
    with protocol:
        serve(sys.stdin.buffer, protocol, cameras, size, task, reset, predict)


if __name__ == "__main__":
    main()
