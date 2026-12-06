"""Run the calibrated station on Modal with the Isaac Sim pip packages."""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("so101-pip-62")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install(
        "libegl1",
        "libvulkan1",
        "libgl1",
        "libglu1-mesa",
        "libxrender1",
        "libxi6",
        "libxrandr2",
        "libxinerama1",
        "libxcursor1",
        "libxkbcommon-x11-0",
        "libsm6",
        "libgomp1",
        "libglib2.0-0t64",
        "libnss3",
        "libxt6t64",
        "vulkan-tools",
    )
    .env(
        {
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "ACCEPT_EULA": "Y",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "OMNI_KIT_ALLOW_ROOT": "1",
        }
    )
    .run_commands(
        "python -m pip install -q --upgrade pip",
        "python -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128",
        "python -m pip install -q --no-cache-dir 'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com",
    )
    .pip_install("h5py==3.15.1")
)

base_image = image
volume = modal.Volume.from_name("so101-station-test", create_if_missing=True)


def add_station_files(image):
    COLLECTOR = Path(__file__).resolve().parent
    PROJECT = COLLECTOR.parents[1]
    image = (
        image.add_local_dir(PROJECT / "assets", "/project/assets")
        .add_local_dir(COLLECTOR / "assets", "/project/src/data-collect/assets")
        .add_local_file(
            PROJECT / "calibrations/station/local-cameras.json",
            "/project/calibrations/station/local-cameras.json",
        )
    )
    for path in sorted(COLLECTOR.iterdir()):
        if path.suffix in {".py", ".toml"} and not path.name.startswith(
            ("test_", "modal_")
        ):
            image = image.add_local_file(path, "/project/src/data-collect/" + path.name)

    return image


if modal.is_local():
    image = add_station_files(base_image)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=24 * 60 * 60,
    max_containers=3,
    cpu=8,
    memory=32768,
    volumes={"/captures": volume},
)
def collect(*args: str):
    """Run collect.py on the worker. Relative output paths use the capture volume."""
    try:
        subprocess.run(
            [sys.executable, "-u", "/project/src/data-collect/collect.py", *args],
            cwd="/captures",
            check=True,
        )
    finally:
        volume.commit()


@app.function(timeout=24 * 60 * 60, volumes={"/captures": volume})
def wrench_pair(prefix: str, seed_a: int, seed_b: int, episodes: int = 50, envs: int = 12):
    """Run two pick collections in separate GPU containers."""
    if Path(prefix).name != prefix or not prefix or min(episodes, envs) < 1:
        raise ValueError("Use a folder name and positive episode and environment counts.")
    if min(seed_a, seed_b) < 0 or abs(seed_b - seed_a) < episodes:
        raise ValueError("Use separate seed ranges.")
    folders = [f"{prefix}-a", f"{prefix}-b"]
    volume.reload()
    for folder in folders:
        if (Path("/captures") / folder).exists():
            raise FileExistsError(folder)
    calls = []
    for folder, seed in zip(folders, (seed_a, seed_b), strict=True):
        call = collect.spawn("planner", "--profile", "cloud", "--task", "pick",
                             "--domain-randomization", "--gripper-wrench", "--envs", str(envs),
                             "--episodes", str(episodes), "--fps", "30", "--physics-hz", "210",
                             "--seed", str(seed), "--output", folder)
        calls.append(call)
        print(f"Started {folder} at seed {seed}, GPU call {call.object_id}", flush=True)
    for call in calls:
        call.get()
