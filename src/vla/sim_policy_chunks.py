"""Serve policy action chunks for independent simulated episodes."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from common import DEFAULT_SIZE, read_meta, resize_frame
from sim_policy import SimJointMap, image_size, reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--task")
    parser.add_argument("--station-calibration", type=Path, default=os.environ.get("SO101_STATION_CALIBRATION"))
    parser.add_argument("--n-action-steps", type=int, default=0)
    args = parser.parse_args()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import torch
    from lerobot.policies.utils import build_inference_frame
    from run_policy import JOINTS, ds_features, load_policy, pick_device

    model = args.model.resolve()
    try:
        meta = read_meta(model)
    except FileNotFoundError:
        if model.parent.parent.name != "checkpoints":
            raise
        run = model.parent.parent.parent
        meta = json.loads(run.with_name(run.name + ".vla_meta.json").read_text())
    cameras = meta["cameras"]
    if len(cameras) != 2 or set(cameras) != {"wrist", "overhead"}:
        raise ValueError(f"Expected overhead and wrist cameras. Got {cameras}.")
    size = image_size(meta.get("size") or DEFAULT_SIZE)
    template = args.task or (meta.get("tasks") or ["pick up a brick"])[0]
    features = ds_features(cameras, size)
    device = torch.device(pick_device(args.device))
    joints = [f"{name}.pos" for name in JOINTS]
    if args.station_calibration and not meta.get("sim_joint_map"):
        meta = {**meta, "sim_joint_map": json.loads(args.station_calibration.read_text())["sim_joint_map"]}
    mapping = SimJointMap(meta, joints)
    policy, pre, post = load_policy(model, str(device), meta.get("rename_map") or {}, args.n_action_steps)
    cfg = policy.config
    if cfg.type == "smolvla":
        if cfg.n_obs_steps != 1 or policy._rtc_enabled():
            raise ValueError("SmolVLA needs one observation and RTC disabled.")
    elif cfg.type == "nat_vla":
        if cfg.n_obs_steps != 1 or cfg.rtc_steps:
            raise ValueError("NAT VLA needs one observation and RTC disabled.")
    elif cfg.type != "diffusion" or cfg.n_obs_steps not in (1, 2):
        raise ValueError("Unsupported policy or observation history.")
    image_keys = list(cfg.image_features)
    action_steps = cfg.n_action_steps
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Select a CPU or CUDA policy device.")
    states = {}
    generators = {}
    source = sys.stdin.buffer

    def read_frames(request):
        width, height = image_size(request["size"])
        history = request.get("history", [request["state"]])
        if len(history) != cfg.n_obs_steps:
            raise ValueError("Missing consecutive policy observations.")
        frames = []
        task = template.replace("{brick_color}", request["brick_color"])
        for raw in history:
            position = np.asarray(raw, dtype=np.float32)
            if position.shape != (6,) or not np.isfinite(position).all():
                raise ValueError("Expected six finite joint positions.")
            observation = dict(zip(joints, map(float, mapping.policy_state(position)), strict=True))
            for name in cameras:
                data = source.read(width * height * 3)
                pixels = np.frombuffer(data, np.uint8).reshape(height, width, 3)
                observation[name] = resize_frame(pixels, size).copy()
            frame = build_inference_frame(observation, device, features, task=task, robot_type="so101_follower")
            frames.append(pre(frame))
        return frames

    def local_actions(chunk):
        if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] < action_steps or chunk.shape[2] != 6:
            raise ValueError(f"Unexpected {cfg.type} action shape {chunk.shape}.")
        actions = torch.cat([post(chunk[:, i]).reshape(1, 6) for i in range(action_steps)])
        return mapping.sim_action(actions.float().cpu().numpy()).astype(np.float32).tolist()

    def diffusion_chunks(requests):
        from diffusers.utils.torch_utils import randn_tensor

        samples = []
        streams = []
        for request in requests:
            pre.reset()
            sample = read_frames(request)
            sample = {key: torch.stack([f[key] for f in sample], dim=1)
                      for key in ["observation.state", *image_keys]}
            samples.append(sample)
            seed = request["seed"]
            if seed not in generators:
                generators[seed] = torch.Generator(device=device).manual_seed(seed)
            streams.append(generators[seed])
        n = len(samples)
        batch = {key: torch.cat([sample[key] for sample in samples]) for key in samples[0]}
        batch["observation.images"] = torch.stack([batch[key] for key in image_keys], dim=2)
        model = policy.diffusion
        condition = model._prepare_global_conditioning(batch)
        # Give each lane its own noise stream for the prior and every DDPM step.
        noise = randn_tensor((n, cfg.horizon, 6), generator=streams, device=device, dtype=condition.dtype)
        predictions = model.conditional_sample(n, global_cond=condition, generator=streams, noise=noise)
        start = cfg.n_obs_steps - 1
        return [local_actions(predictions[i:i + 1, start:start + action_steps]) for i in range(n)]

    reply(protocol, {"ready": True, "cameras": cameras, "size": size,
                     "history": cfg.n_obs_steps, "batched": cfg.type == "diffusion"})
    for line in source:
        request = json.loads(line)
        if request["op"] == "end":
            states.pop(request["seed"], None)
            generators.pop(request["seed"], None)
            reply(protocol, {"ok": True})
            continue
        if cfg.type == "diffusion":
            if request["op"] not in ("chunk", "chunks"):
                raise ValueError("Expected a Diffusion chunk request.")
            with torch.inference_mode():
                results = diffusion_chunks(request["requests"] if request["op"] == "chunks" else [request])
            reply(protocol, {"chunks": results} if request["op"] == "chunks" else {"actions": results[0]})
            continue
        if request["op"] != "chunk":
            raise ValueError("Expected a chunk request.")
        seed = request["seed"]
        if seed in states:
            cpu_state, cuda_state = states[seed]
            torch.set_rng_state(cpu_state)
            if device.type == "cuda":
                torch.cuda.set_rng_state(cuda_state, device)
        else:
            torch.manual_seed(seed)
        policy.reset()
        pre.reset()
        post.reset()
        with torch.inference_mode():
            result = local_actions(policy.predict_action_chunk(read_frames(request)[0]))
        states[seed] = torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        reply(protocol, {"actions": result})


if __name__ == "__main__":
    main()
