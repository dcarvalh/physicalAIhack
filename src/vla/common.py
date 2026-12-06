"""Shared constants and preprocessing for the VLA pipeline.

Everything that must be identical at training time (prepare_dataset.py) and on
the robot (run_policy.py) lives here: camera names, image size, resize method,
camera-slot mapping per pretrained policy and the exact task texts.
"""

from __future__ import annotations

import json
from pathlib import Path

# No numpy/cv2 at import time: modal_train.py imports this module from a bare `uvx modal` env.

# Exact task texts (never vary the wording; see docs in the record of work).
TASK_PRESENT = "pick up a brick and present it to the camera"
TASK_PLACE_GREEN = "place the brick on the green plate"
TASK_PLACE_BLUE = "place the brick on the blue plate"
TASKS = (TASK_PRESENT, TASK_PLACE_GREEN, TASK_PLACE_BLUE)

# Studio camera names (as recorded; note the trailing space on "overhead camera ")
# -> short names used in the cleaned dataset and on the robot.
STUDIO_CAMERA_MAP = {
    "overhead camera ": "overhead",
    "end effector cam": "wrist",
    "table side camera": "side",
}
CAMERAS = ("overhead", "wrist", "side")
IMAGE_PREFIX = "observation.images."

# Default stored/inferred image size (width, height). 16:9 like the 1280x720
# capture, so nothing is cropped. SmolVLA pads to 512x512 and Pi0.5 to 224x224
# internally; ACT uses this size directly.
DEFAULT_SIZE = (640, 360)

# Map dataset cameras to the slots of pretrained checkpoints.
# ACT and NAT VLA use the dataset camera names.
POLICY_CAMERA_SLOTS = {
    "smolvla": {"overhead": "camera1", "wrist": "camera2", "side": "camera3"},
    "pi05": {"overhead": "base_0_rgb", "wrist": "left_wrist_0_rgb", "side": "right_wrist_0_rgb"},
    "g05": {"overhead": "exterior", "wrist": "wrist_right"},
    "nat_vla": {},
    "act": {},
}

META_FILE = "vla_meta.json"
LEROBOT_VERSION = "0.7.0"
NAT_LEROBOT_REVISION = "e5be0c16be1df4ae004abb4167842a7456c4cd54"


def resize_frame(img, size: tuple[int, int] = DEFAULT_SIZE):
    """Resize an HxWx3 uint8 RGB frame (numpy) to (width, height) with area interpolation.

    Used both when building the training dataset and on every live camera frame.
    """
    import cv2

    w, h = size
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def dataset_camera_keys(features: dict) -> dict[str, str]:
    """Find the RGB camera keys in station and Studio datasets."""
    keys = {}
    for camera in CAMERAS:
        canonical = IMAGE_PREFIX + camera
        if canonical in features:
            keys[camera] = canonical
    for name, camera in STUDIO_CAMERA_MAP.items():
        source = IMAGE_PREFIX + name
        if source in features:
            keys.setdefault(camera, source)
    for camera in CAMERAS:
        source = IMAGE_PREFIX + camera + "_rgb"
        if source in features:
            keys.setdefault(camera, source)
    return keys


def rename_map(policy: str, cameras=CAMERAS, source_keys: dict | None = None) -> dict[str, str]:
    """Full LeRobot feature-key rename map (dataset key -> policy key)."""
    slots = POLICY_CAMERA_SLOTS[policy]
    if policy == "g05":
        missing = slots.keys() - set(cameras)
        if missing:
            raise ValueError(f"G0.5 needs the overhead and wrist cameras. Missing: {', '.join(sorted(missing))}")
    source_keys = source_keys or {}
    return {source_keys.get(c, IMAGE_PREFIX + c): IMAGE_PREFIX + slots[c] for c in cameras if c in slots}


def read_meta(model_dir: str | Path) -> dict:
    """Read vla_meta.json from a checkpoint dir or any of its parents."""
    p = Path(model_dir).resolve()
    for d in (p, *p.parents):
        f = d / META_FILE
        if f.exists():
            return json.loads(f.read_text())
    raise FileNotFoundError(f"{META_FILE} not found in {p} or its parents")


# Use short training schedules for the first runs on the station dataset.
POLICY_DEFAULTS = {
    "act": {
        "gpu": "L40S", "steps": 20_000, "batch_size": 32, "save_every": 5_000,
        "args": ["--policy.type=act"],
    },
    "smolvla": {
        "gpu": "L40S", "steps": 10_000, "batch_size": 64, "save_every": 2_500,
        "args": ["--policy.path=lerobot/smolvla_base"],
    },
    "pi05": {
        "gpu": "H100", "steps": 3_000, "batch_size": 32, "save_every": 0,
        "args": ["--policy.path=lerobot/pi05_base", "--policy.dtype=bfloat16",
                 "--policy.gradient_checkpointing=true", "--policy.compile_model=false"],
        "hf_secret": True,
    },
    "g05": {
        "gpu": "H100", "steps": 3_000, "batch_size": 4, "save_every": 0,
        "args": [
            "--policy.path=lerobot/g05_so101",
            "--policy.runtime_system=system1",
            "--policy.use_language_recipe=false",
            "--policy.use_relative_actions=false",
            "--policy.use_stepwise_action_norm=false",
            "--policy.joint_signs=[]",
            "--policy.joint_offsets=[]",
        ],
    },
    "nat_vla": {
        "gpu": "L40S", "steps": 10_000, "batch_size": 8, "save_every": 2_500,
        "args": [
            "--policy.type=nat_vla",
            "--policy.vlm=ahad-j/nat-vla-450m",
            "--policy.setup=single so100/so101 robotic arm in molmoact2",
            "--policy.control_mode=absolute joint pose",
        ],
    },
}


def build_train_cmd(policy: str, dataset: str, data_dir: str, run_dir: str, steps: int, batch_size: int,
                    save_every: int, augment: bool = True, cameras=CAMERAS, device: str = "cuda",
                    num_workers: int = 6, source_keys: dict | None = None) -> list[str]:
    """The lerobot-train command line used on Modal (and for local smoke tests)."""
    cmd = [
        "lerobot-train",
        f"--dataset.repo_id=local/{dataset.replace('/', '-')}", f"--dataset.root={data_dir}",
        f"--dataset.image_transforms.enable={'true' if augment else 'false'}",
        *POLICY_DEFAULTS[policy]["args"],
        f"--policy.device={device}", "--policy.push_to_hub=false",
        f"--output_dir={run_dir}", f"--job_name={Path(run_dir).name}",
        f"--steps={steps}", f"--batch_size={batch_size}", f"--save_freq={save_every or steps}",
        f"--num_workers={num_workers}", "--log_freq=100", "--trackio.enable=false",
    ]
    if policy in ("smolvla", "pi05", "nat_vla"):
        cmd.append(f"--policy.scheduler_decay_steps={steps}")
    if policy in ("smolvla", "pi05", "g05", "nat_vla"):
        warmup_limit = 200 if policy == "nat_vla" else 1000
        cmd.append(f"--policy.scheduler_warmup_steps={min(warmup_limit, max(1, steps // 10))}")
    rmap = rename_map(policy, cameras, source_keys)
    if rmap:
        cmd.append(f"--rename_map={json.dumps(rmap)}")
    return cmd
