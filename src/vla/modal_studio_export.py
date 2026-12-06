"""Export completed station SmolVLA runs on Modal CPUs.

Deploy the exporter with `modal deploy modal_studio_export.py`. Start the observer
once with `modal run --detach modal_studio_export.py::watch`.
Run one completed export with `modal run modal_studio_export.py::export --run-name NAME`.
The verified Studio checkpoint and OpenVINO files are in the ZIP archive at
`vla-runs:/NAME/studio-010000.zip`.
"""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_STORED, ZipFile

import modal

STUDIO = "d5700783f671fcb82958e52e36611203949de418"
RUNTIME = "9cc1c8754ee9fa53db0f3851f6ebf74ac4cd8449"
RUNS = tuple("pick-mix-20261206-r2-smolvla-" + ratio for ratio in ("sim1-real4", "sim1-real1", "sim4-real1"))
STEP = "010000"
VOLUME_ROOT = Path("/runs")
ARCHIVE = f"studio-{STEP}.zip"
PYTHON = "/opt/studio-env/bin/python"
app = modal.App("physicalaihack-station-studio-export")
runs = modal.Volume.from_name("vla-runs")
cache = modal.Volume.from_name("vla-hf-cache")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "swig", "pkg-config")
    .pip_install("uv==0.13.9")
    .env({"UV_PROJECT_ENVIRONMENT": "/opt/studio-env", "UV_LINK_MODE": "copy"})
    .run_commands(
        "git init -q /opt/studio",
        f"git -C /opt/studio fetch -q --depth=1 https://github.com/open-edge-platform/physical-ai-studio.git {STUDIO}",
        f"git -C /opt/studio checkout -q --detach {STUDIO}",
        f"grep -Fq '{RUNTIME}' /opt/studio/library/uv.lock",
        "cd /opt/studio/library && uv sync --frozen --no-dev --extra cpu --extra smolvla",
        f"""{PYTHON} -c "from importlib.metadata import version; import torch; from physicalai.inference import InferenceModel; from physicalai.policies.smolvla import SmolVLA; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; assert version('lerobot') == '0.7.0'; assert torch.version.cuda is None" """,
    )
    .env({"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
          "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1"})
)
if modal.is_local():
    for filename in ("studio_export_smol.py", "common.py"):
        image = image.add_local_file(Path(__file__).with_name(filename), "/opt/export/" + filename)


def model_path(run_name):
    if run_name not in RUNS:
        raise ValueError(f"Unknown station training run: {run_name}")
    return VOLUME_ROOT / run_name / "checkpoints" / STEP / "pretrained_model"


@app.function(image=image, cpu=8, memory=49152, timeout=7200, max_containers=3,
              volumes={"/runs": runs, "/hf": cache.read_only()})
def export(run_name: str):
    """Build and check a Studio import archive for one final checkpoint."""
    runs.reload()
    model = model_path(run_name)
    run = VOLUME_ROOT / run_name
    marker = json.loads((model / "vla_meta.json").read_text())
    if marker.get("run_name", run_name) != run_name:
        raise ValueError("The checkpoint metadata names a different run.")
    target = run / ARCHIVE
    if target.is_file():
        return str(target)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        subprocess.run([PYTHON, "/opt/export/studio_export_smol.py", "--model", str(model),
                        "--run-dir", str(folder), "--device", "cpu"], check=True)
        package = folder / "exports/openvino"
        for filename in ("smolvla.xml", "smolvla.bin", "tokenizer.xml", "tokenizer.bin", "manifest.json"):
            if not (package / filename).is_file():
                raise FileNotFoundError(package / filename)
        archive = folder / ARCHIVE
        with ZipFile(archive, "x", ZIP_STORED, allowZip64=True) as z:
            for file in [folder / "model.ckpt", *sorted(package.rglob("*"))]:
                if file.is_file():
                    z.write(file, file.relative_to(folder))
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("The Studio archive failed its checksum test.")
        # Copy to the run volume only after model and archive checks pass.
        with TemporaryDirectory(prefix=".studio-", dir=run) as staging:
            saved = Path(staging) / ARCHIVE
            shutil.copyfile(archive, saved)
            if not target.exists():
                saved.rename(target)
        runs.commit()
        print(f"Published {target} ({target.stat().st_size} bytes).", flush=True)
    return str(target)


@app.function(cpu=0.125, memory=256, timeout=86400, volumes={"/runs": runs.read_only()})
def watch():
    """Submit one CPU export per verified final checkpoint and report its result."""
    waiting = set(RUNS)
    worker = modal.Function.from_name(app.name, "export")
    calls = {}
    deadline = time.monotonic() + 21 * 3600
    while waiting:
        runs.reload()
        for name in sorted(waiting):
            if (model_path(name) / "vla_meta.json").is_file():
                calls[name] = worker.spawn(name)
                waiting.remove(name)
                print(f"Submitted {name} for Studio export, call {calls[name].object_id}.", flush=True)
        if waiting:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing final checkpoint metadata for {sorted(waiting)}")
            time.sleep(60)
    failures = {}
    for name, call in calls.items():
        try:
            print(f"{name}: {call.get()}", flush=True)
        except Exception as exc:
            failures[name] = str(exc)
    if failures:
        raise RuntimeError(f"Studio export failed: {failures}")
