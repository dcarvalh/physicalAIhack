"""Train SmolVLA, Pi0.5, ACT, G0.5, or NAT VLA on Modal.

One-time:
  uvx --from 'modal>=1.6.3,<2' modal setup                  # Modal token (~/.modal.toml)
  uvx --from 'modal>=1.6.3,<2' modal secret create huggingface HF_TOKEN=hf_...   # Pi0.5 only
      (the HF account must have accepted google/paligemma-3b-pt-224's licence)

Train (uploads ~/vla-data/<dataset> to the 'vla-data' volume on first use):
  M="uvx --from modal>=1.6.3,<2 modal"
  $M run --detach src/vla/modal_train.py::main --policy smolvla --dataset present_v1
  $M run --detach src/vla/modal_train.py::main --policy pi05 --dataset present_v1 --steps 3000
  $M run --detach src/vla/modal_train.py::main --policy act --dataset present_v1
  $M run --detach src/vla/modal_train.py::main --policy g05 --dataset present_v1
  $M run --detach src/vla/modal_train.py::main --policy nat_vla --dataset present_v1
Options: --steps --batch-size --gpu --cpu --memory --num-workers --run-name
         --extra "--policy.x=y ..." --reupload --resume --no-augment

Progress / results:
  $M app logs physicalaihack-vla         # or the Modal web UI
  $M run src/vla/modal_train.py::runs    # list runs + checkpoints
  $M run src/vla/modal_train.py::fetch --run-name <run>   # -> ~/vla-runs/<run>/
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    IMAGE_PREFIX,
    LEROBOT_VERSION,
    NAT_LEROBOT_REVISION,
    POLICY_DEFAULTS,
    build_train_cmd,
    dataset_camera_keys,
    rename_map,
)

APP_NAME = "physicalaihack-vla"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("vla-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("vla-runs", create_if_missing=True)
hf_vol = modal.Volume.from_name("vla-hf-cache", create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
)
image = (
    base_image.pip_install(f"lerobot[training,smolvla,pi,g05]=={LEROBOT_VERSION}")
    .run_commands("python -c 'import lerobot.scripts.lerobot_train, lerobot.policies.smolvla.modeling_smolvla, "
                  "lerobot.policies.pi05.modeling_pi05, lerobot.policies.act.modeling_act, "
                  "lerobot.policies.g05.modeling_g05'")
    .add_local_python_source("common")
)
nat_image = (
    base_image.pip_install(
        "lerobot[training,nat_vla] @ git+https://github.com/huggingface/lerobot.git@"
        + NAT_LEROBOT_REVISION
    )
    .run_commands("python -c 'import lerobot.scripts.lerobot_train, lerobot.policies.nat_vla.modeling_nat_vla'")
    .add_local_python_source("common")
)
train_options = {
    "gpu": "L40S", "cpu": 8, "memory": 65536, "timeout": 24 * 3600,
    "volumes": {"/data": data_vol, "/runs": runs_vol, "/hf": hf_vol},
}


def _train(cmd: list[str], run_dir: str, meta: dict) -> int:
    data_vol.reload()
    if not meta.get("tasks"):
        import pandas as pd

        tasks = Path("/data") / meta["dataset"] / "meta/tasks.parquet"
        meta["tasks"] = pd.read_parquet(tasks).sort_values("task_index").index.tolist()
    run = Path(run_dir)
    run.parent.mkdir(parents=True, exist_ok=True)
    meta_path = run.parent / f"{run.name}.vla_meta.json"  # written next to the run dir; copied in below
    meta_path.write_text(json.dumps(meta, indent=2))
    runs_vol.commit()
    print("$", shlex.join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    if run.exists():
        (run / "vla_meta.json").write_text(json.dumps(meta | {"train_seconds": round(time.time() - t0)}, indent=2))
    runs_vol.commit()
    hf_vol.commit()
    print(f"lerobot-train exit code {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


@app.function(image=image, **train_options)
def train(cmd: list[str], run_dir: str, meta: dict) -> int:
    return _train(cmd, run_dir, meta)


@app.function(image=nat_image, **train_options)
def train_nat(cmd: list[str], run_dir: str, meta: dict) -> int:
    return _train(cmd, run_dir, meta)


def _checkpoints(run_name: str) -> list[str]:
    """Numeric checkpoint dirs of a run, ascending (the 'last' symlink is not used)."""
    try:
        names = [x.path.rsplit("/", 1)[-1] for x in runs_vol.listdir(f"/{run_name}/checkpoints")]
    except Exception:  # noqa: BLE001
        return []
    return sorted((n for n in names if n.isdigit()), key=int)


def _exists_file(path: str) -> bool:
    try:
        return any(e.type == modal.volume.FileEntryType.FILE for e in runs_vol.listdir(path))
    except Exception:  # noqa: BLE001
        return False


def _exists(vol: modal.Volume, path: str) -> bool:
    try:
        return len(vol.listdir(path)) > 0
    except Exception:  # noqa: BLE001 - NotFoundError / FileNotFoundError across modal versions
        return False


@app.local_entrypoint()
def main(policy: str, dataset: str, steps: int = 0, batch_size: int = 0, gpu: str = "",
         run_name: str = "", extra: str = "", data_root: str = "~/vla-data",
         reupload: bool = False, resume: bool = False, no_augment: bool = False,
         save_every: int = -1, hf_secret: bool = False, cpu: int = 8, memory: int = 65536,
         num_workers: int = 6):
    if policy not in POLICY_DEFAULTS:
        sys.exit(f"--policy must be one of {list(POLICY_DEFAULTS)}")
    d = POLICY_DEFAULTS[policy]
    steps = steps or d["steps"]
    batch_size = batch_size or d["batch_size"]
    gpu = gpu or d["gpu"]
    save_every = d["save_every"] if save_every < 0 else save_every
    save_every = save_every or steps

    local = Path(data_root).expanduser() / dataset
    upload = reupload or not _exists(data_vol, f"/{dataset}")
    prep = {}
    if upload:
        if not (local / "meta/info.json").is_file():
            sys.exit(f"{local} not found; run prepare_dataset.py first")
        info = json.loads((local / "meta/info.json").read_text())
        if (local / "prep_report.json").is_file():
            prep = json.loads((local / "prep_report.json").read_text())
    else:
        info = json.loads(b"".join(data_vol.read_file(f"{dataset}/meta/info.json")))
        if _exists(data_vol, f"/{dataset}/prep_report.json"):
            prep = json.loads(b"".join(data_vol.read_file(f"{dataset}/prep_report.json")))
    source_keys = dataset_camera_keys(info["features"])
    cameras = prep.get("cameras", list(source_keys))
    try:
        rmap = rename_map(policy, cameras)
    except ValueError as exc:
        sys.exit(str(exc))
    if policy in ("act", "nat_vla"):
        rmap = {IMAGE_PREFIX + c: source_keys[c] for c in cameras if source_keys[c] != IMAGE_PREFIX + c}
    size = prep.get("size")
    if not size and cameras:
        feature = info["features"][source_keys[cameras[0]]]
        shape = dict(zip(feature["names"], feature["shape"], strict=True))
        size = [shape["width"], shape["height"]]

    if not run_name:
        if resume:
            sys.exit("--resume needs --run-name")
        run_name = f"{policy}_{dataset.replace('/', '-')}_{time.strftime('%m%d-%H%M')}"
    run_dir = f"/runs/{run_name}"

    if resume:
        ckpts = _checkpoints(run_name)
        if not ckpts:
            sys.exit(f"no checkpoints to resume in {run_dir}")
        cmd = ["lerobot-train", f"--config_path={run_dir}/checkpoints/{ckpts[-1]}/pretrained_model/train_config.json",
               "--resume=true"]
    else:
        cmd = build_train_cmd(policy, dataset, f"/data/{dataset}", run_dir, steps, batch_size, save_every,
                              augment=not no_augment, cameras=cameras, num_workers=num_workers,
                              source_keys=source_keys)
    cmd += shlex.split(extra)

    if upload:
        print(f"Uploading {local} -> volume vla-data:/{dataset} ...")
        with data_vol.batch_upload(force=True) as b:
            b.put_directory(str(local), f"/{dataset}")

    meta = {
        "policy": policy, "dataset": dataset, "run_name": run_name, "rename_map": rmap,
        "cameras": cameras, "dataset_camera_keys": source_keys,
        "size": size, "tasks": prep.get("tasks"), "fps": info.get("fps"),
        "steps": steps, "batch_size": batch_size, "gpu": gpu, "cpu": cpu, "memory_mib": memory,
        "lerobot": LEROBOT_VERSION, "cmd": cmd,
    }
    if policy == "nat_vla":
        meta["lerobot"] = NAT_LEROBOT_REVISION

    secrets = [modal.Secret.from_name("huggingface")] if (d.get("hf_secret") or hf_secret) else []
    print(f"Run {run_name}: {policy} on {gpu}, {steps} steps, batch {batch_size}, rename {rmap}")
    trainer = train_nat if policy == "nat_vla" else train
    rc = trainer.with_options(gpu=gpu, cpu=cpu, memory=memory, secrets=secrets).remote(cmd, run_dir, meta)
    if rc:
        sys.exit(rc)
    print(f"Done (exit {rc}). Fetch: modal run src/vla/modal_train.py::fetch --run-name {run_name}")


@app.local_entrypoint()
def runs():
    for e in sorted(runs_vol.listdir("/"), key=lambda e: e.path):
        if e.type != modal.volume.FileEntryType.DIRECTORY:
            continue
        ckpts = _checkpoints(e.path)
        print(f"{e.path:50s} checkpoints: {', '.join(ckpts) or '-'}")


@app.local_entrypoint()
def fetch(run_name: str, step: str = "", out_root: str = "~/vla-runs"):
    """Download vla_meta.json + one checkpoint's pretrained_model (default: highest step)."""
    out = Path(out_root).expanduser() / run_name
    base = f"/{run_name}"
    ckpts = _checkpoints(run_name)
    if not ckpts:
        sys.exit(f"no checkpoints in {base}")
    step = step or ckpts[-1]
    src = f"{base}/checkpoints/{step}/pretrained_model"
    files = [x.path for x in runs_vol.listdir(src, recursive=True) if x.type == modal.volume.FileEntryType.FILE]
    # vla_meta.json is written into the run dir only when training ends; a stopped run only has
    # the copy written at launch, /<run>.vla_meta.json.
    meta_src = f"{base}/vla_meta.json" if _exists_file(f"{base}/vla_meta.json") else f"{base}.vla_meta.json"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "vla_meta.json", "wb") as fh:
        fh.writelines(runs_vol.read_file(meta_src.lstrip("/")))
    print(f"{out / 'vla_meta.json'} (from {meta_src})")
    for f in files:
        rel = f.lstrip("/")[len(run_name) + 1:]
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as fh:
            fh.writelines(runs_vol.read_file(f.lstrip("/")))
        print(f"{dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    print(f"\nModel: {out}/checkpoints/{step}/pretrained_model")
