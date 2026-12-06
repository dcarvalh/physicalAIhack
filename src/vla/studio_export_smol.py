"""Convert a station LeRobot SmolVLA pick checkpoint to a Studio checkpoint and OpenVINO package."""

import argparse
import gc
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file

from common import IMAGE_PREFIX, STUDIO_CAMERA_MAP, read_meta

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
CAMERAS = ("overhead", "wrist")
STUDIO_NAMES = {short: name for name, short in STUDIO_CAMERA_MAP.items()}


def read_processor(model, kind, step_name):
    steps = json.loads((model / f"policy_{kind}.json").read_text())["steps"]
    step, = [s for s in steps if s["registry_name"] == step_name]
    return step


def checkpoint_tokenizer(model):
    """Read the exact tokenizer files that the trained LeRobot processor saved."""
    step = read_processor(model, "preprocessor", "tokenizer_processor")
    relative = Path(step["artifacts"]["tokenizer_name"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("The checkpoint tokenizer must use a relative artifact path.")
    root = model / relative
    files = {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}
    if not {"tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("The checkpoint is missing its trained fast tokenizer.")
    return files


def attach_tokenizer(studio, files):
    """Restore the saved tokenizer without a machine-specific path or a Hub request."""
    from transformers import AutoTokenizer

    with TemporaryDirectory() as work:
        for name, contents in files.items():
            if Path(name).name != name:
                raise ValueError("Expected a flat tokenizer artifact.")
            (Path(work) / name).write_bytes(contents)
        tokenizer = AutoTokenizer.from_pretrained(work, local_files_only=True, use_fast=True)
    studio._preprocessor._tokenizer = tokenizer


def trained_stats(model, feature, kind, step_name):
    step = read_processor(model, kind, step_name)
    mode = "ACTION" if feature == "action" else "STATE"
    if step["config"]["norm_map"][mode] != "MEAN_STD":
        raise ValueError(f"{feature} requires a MEAN_STD processor.")
    tensors = load_file(str(model / step["state_file"]))
    result = {"name": feature.removeprefix("observation."), "shape": (6,), "type": mode}
    for key in ("mean", "std"):
        value = tensors[f"{feature}.{key}"].numpy()
        if value.shape != (6,) or not np.isfinite(value).all() or (key == "std" and np.any(value <= 0)):
            raise ValueError(f"Invalid trained {feature}.{key}.")
        result[key] = value.tolist()
    return result


def station_features(model, config, meta):
    if (config["type"] != "smolvla" or config["empty_cameras"] != 0
            or config["adapt_to_pi_aloha"] or config["use_delta_joint_actions_aloha"]
            or config["n_obs_steps"] != 1 or config.get("rtc_config")
            or config["normalization_mapping"]["VISUAL"] != "IDENTITY"):
        raise ValueError("Expected the two-camera station SmolVLA policy with absolute joint targets.")
    if meta["joint_names"] != JOINTS or set(meta["cameras"]) != set(CAMERAS) or meta["size"] != [640, 360]:
        raise ValueError("Expected the station joint order and 640 by 360 overhead and wrist cameras.")
    if config["input_features"]["observation.state"]["shape"] != [6] or config["output_features"]["action"]["shape"] != [6]:
        raise ValueError("Expected six state values and six action values.")
    trained_map = read_processor(model, "preprocessor", "rename_observations_processor")["config"]["rename_map"]
    raw = meta["dataset_camera_keys"]
    slots = [trained_map[raw[name]] for name in CAMERAS]
    available_slots = [k for k in config["input_features"] if k in slots]
    if slots != [IMAGE_PREFIX + "camera1", IMAGE_PREFIX + "camera2"] or available_slots != slots or trained_map != meta["rename_map"]:
        raise ValueError("Training camera order must be overhead to camera1 and wrist to camera2.")
    stats = {"observation.state": trained_stats(model, "observation.state", "preprocessor", "normalizer_processor")}
    for name in CAMERAS:
        camera = STUDIO_NAMES[name]
        stats[IMAGE_PREFIX + camera] = {"name": camera, "shape": (3, 360, 640), "type": "VISUAL"}
    stats["action"] = trained_stats(model, "action", "postprocessor", "unnormalizer_processor")
    return stats


def make_studio_policy(config, stats, reference):
    from physicalai.policies.smolvla import SmolVLA

    # These options set the native architecture and the same backbone dtype as LeRobot.
    options = {k: v for k, v in config.items() if k in inspect.signature(SmolVLA.__init__).parameters}
    options.update(pretrained_name_or_path=None, dtype="bfloat16" if config["load_vlm_weights"] else "float32",
                   dataset_stats=stats, num_cameras=2, compile_model=False,
                   image_key_reorder_map={STUDIO_NAMES[name]: i for i, name in enumerate(CAMERAS)})
    studio = SmolVLA(**options).eval()
    # The source was loaded strictly, including tied parameters. Use its complete state dict.
    weights = reference.model.state_dict()
    target = studio.model._model
    expected = target.state_dict()
    # Studio adds a target-time MLP for SnapFlow. Standard SmolVLA never calls this branch.
    if studio.config.snapflow_enabled:
        raise ValueError("SnapFlow must be disabled for a LeRobot SmolVLA checkpoint.")
    for layer in ("target_time_mlp_in", "target_time_mlp_out"):
        for suffix in ("weight", "bias"):
            name = f"{layer}.{suffix}"
            if name in expected and name not in weights:
                weights[name] = torch.zeros_like(expected[name])
    target.load_state_dict(weights, strict=True)
    return studio


def sample(meta, stats, config):
    rng = np.random.default_rng(413)
    state = np.array(stats["observation.state"]["mean"], dtype=np.float32)[None, :]
    state += np.array(stats["observation.state"]["std"], dtype=np.float32)[None, :] * .25
    inputs = {"state": state, "task": [meta["tasks"][0]],
              "noise": rng.standard_normal((1, config["chunk_size"], config["max_action_dim"]), dtype=np.float32)}
    for name in CAMERAS:
        inputs["images." + STUDIO_NAMES[name]] = rng.integers(0, 256, (1, 360, 640, 3), dtype=np.uint8)
    return inputs


def compare(name, expected, actual, *, atol, mean_tol):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"Invalid {name} actions. Expected {expected.shape}, received {actual.shape}.")
    error = np.abs(actual - expected)
    print(f"{name}: shape {actual.shape}, mean absolute error {error.mean():.5g}, maximum {error.max():.5g}", flush=True)
    if error.max() > atol or error.mean() > mean_tol:
        raise ValueError(f"{name} action differences exceed {atol} maximum or {mean_tol} mean station units.")


@torch.inference_mode()
def check_native(reference, studio, pre, post, inputs, meta, device):
    tensors = {"state": torch.from_numpy(inputs["state"]).to(device), "task": inputs["task"]}
    raw = {"observation.state": tensors["state"], "task": inputs["task"]}
    for name in CAMERAS:
        key = "images." + STUDIO_NAMES[name]
        image = torch.from_numpy(inputs[key]).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255
        tensors[key] = image
        raw[meta["dataset_camera_keys"][name]] = image
    noise = torch.from_numpy(inputs["noise"]).to(device)
    reference.reset()
    chunk = reference.predict_action_chunk(pre(raw), noise=noise.clone())
    expected = post(chunk).detach().float().cpu().numpy()
    processed = studio._preprocessor(tensors)
    processed["noise"] = noise.clone()
    predicted = studio.model.predict_action_chunk(processed)
    actual = studio._postprocessor({"action": predicted})["action"].detach().float().cpu().numpy()
    if expected.shape != (1, reference.config.chunk_size, 6):
        raise ValueError(f"Unexpected reference action shape {expected.shape}.")
    compare("Studio eager against LeRobot", expected, actual, atol=1., mean_tol=.25)
    return expected[0, :studio.config.n_action_steps]


def check_manifest(package, stats, config):
    manifest = json.loads((package / "manifest.json").read_text())["model"]
    features = [f["init_args"] for f in manifest["input_features"]]
    cameras = [f for f in features if f["ftype"] == "VISUAL"]
    names = ["images." + STUDIO_NAMES[name] for name in CAMERAS]
    if [f["name"] for f in cameras] != names or any(f["shape"] != [3, 360, 640] for f in cameras):
        raise ValueError("The export manifest has incorrect camera names, order or sizes.")
    for group, proc, name, feature in [("preprocessors", "normalize", "state", "observation.state"),
                                        ("postprocessors", "denormalize", "action", "action")]:
        step, = [v for v in manifest[group] if v.get("type") == proc]
        if step["mode"] != "mean_std":
            raise ValueError(f"Incorrect export normalization mode for {name}.")
        for key in ("mean", "std"):
            np.testing.assert_array_equal(step["stats"][name][key], stats[feature][key])
    output, = manifest["output_features"]
    if output["init_args"]["shape"] != [config["chunk_size"], 6]:
        raise ValueError("The export manifest has incorrect action dimensions.")


def convert(model, run_dir, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lightning.pytorch import __version__ as lightning_version
    from physicalai.inference import InferenceModel
    from physicalai.policies.smolvla import SmolVLA

    exports = run_dir / "exports"
    destination = exports / "openvino"
    native_file = run_dir / "model.ckpt"
    if destination.exists() or native_file.exists():
        raise FileExistsError(f"A Studio package or checkpoint already exists under {run_dir}.")
    config = json.loads((model / "config.json").read_text())
    meta = read_meta(model)
    stats = station_features(model, config, meta)
    source_config = PreTrainedConfig.from_pretrained(model)
    source_config.device = device
    reference = get_policy_class("smolvla").from_pretrained(model, config=source_config, strict=True).eval()
    tokenizer_files = checkpoint_tokenizer(model)
    studio = make_studio_policy(config, stats, reference).to(device)
    attach_tokenizer(studio, tokenizer_files)
    pre, post = make_pre_post_processors(source_config, pretrained_path=str(model),
                                         preprocessor_overrides={"device_processor": {"device": device}})
    inputs = sample(meta, stats, config)
    expected = check_native(reference, studio, pre, post, inputs, meta, device)
    del reference, pre, post
    gc.collect()
    exports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".studio-export-", dir=run_dir) as work:
        work = Path(work)
        checkpoint = work / "model.ckpt"
        studio.cpu()
        # This is the Lightning weights checkpoint format used by Studio's own restore tests.
        torch.save({"state_dict": studio.state_dict(), "hyper_parameters": dict(studio.hparams),
                    "pytorch-lightning_version": lightning_version, "rtc_enabled": False,
                    "lerobot_tokenizer_files": tokenizer_files}, checkpoint)
        del studio
        gc.collect()
        studio = SmolVLA.load_from_checkpoint(str(checkpoint), map_location="cpu", strict=True).eval()
        saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        attach_tokenizer(studio, saved["lerobot_tokenizer_files"])
        del saved
        package = work / "openvino"
        package.mkdir()
        studio.export(package / "smolvla.xml", backend="openvino")
        del studio
        gc.collect()
        check_manifest(package, stats, config)
        runtime = InferenceModel(str(package), backend="openvino", device="CPU")
        result = np.asarray(runtime.predict_action_chunk(inputs), dtype=np.float32)
        compare("Studio OpenVINO against LeRobot", expected, result, atol=1.5, mean_tol=.35)
        checkpoint.rename(native_file)
        package.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    convert(args.model, args.run_dir, args.device)
