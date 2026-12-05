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

volume = modal.Volume.from_name("so101-station-test", create_if_missing=True)
if modal.is_local():
    COLLECTOR = Path(__file__).resolve().parent
    PROJECT = COLLECTOR.parents[1]
    image = (
        image.add_local_dir(PROJECT / "assets", "/project/assets")
        .add_local_dir(COLLECTOR / "assets", "/project/src/data-collect/assets")
        .add_local_file(
            PROJECT / "calibrations/station/local-cameras.json",
            "/project/local-cameras.json",
        )
    )
    for path in sorted(COLLECTOR.iterdir()):
        if path.suffix in {".py", ".toml"} and not path.name.startswith(
            ("test_", "modal_")
        ):
            image = image.add_local_file(path, "/project/src/data-collect/" + path.name)


@app.function(
    image=image,
    gpu="L40S",
    timeout=2400,
    max_containers=3,
    cpu=8,
    memory=32768,
    volumes={"/captures": volume},
)
def collect(seed: int = 0, count: int = 1, run: str = "port62"):
    if count < 1 or seed < 0:
        raise ValueError("Use a positive count and a nonnegative seed.")
    if not run or Path(run).name != run or run in {".", ".."}:
        raise ValueError("Use a single directory name.")
    out = Path("/captures") / run / f"seed-{seed}-count-{count}"
    out.mkdir(parents=True, exist_ok=True)
    before = set(out.glob("episode-*.h5"))
    if before:
        raise FileExistsError(f"Completed recordings already exist in {out}")
    cmd = [
        sys.executable,
        "-u",
        "collect.py",
        "planner",
        "--profile",
        "cloud",
        "--envs",
        str(count),
        "--seed",
        str(seed),
        "--physics-hz",
        "200",
        "--fps",
        "50",
        "--calibration",
        "/project/local-cameras.json",
        "--output",
        str(out),
    ]
    with (out / "collector.log").open("w", buffering=1) as log:
        proc = subprocess.Popen(
            cmd,
            cwd="/project/src/data-collect",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        for line in proc.stdout:
            log.write(line)
            if any(
                key in line
                for key in (
                    "Error",
                    "Traceback",
                    "Environment ",
                    "Saved ",
                    "Rejected ",
                    "RuntimeWarning",
                    "PORT ",
                )
            ):
                print(line.rstrip(), flush=True)
        status = proc.wait()
    volume.commit()
    print((out / "collector.log").read_text()[-4500:], flush=True)
    saved = len(list(out.glob("episode-*.h5")))
    if status or saved != count:
        raise RuntimeError(
            f"Collector exit {status}. Saved {saved} of {count} in {out}."
        )
    return saved


@app.local_entrypoint()
def batch(seed: int = 0, count: int = 10, run: str = "port62", seeds: str = ""):
    """Run each seed on one worker and retain each completed recording."""
    if count < 1:
        raise ValueError("Use a positive episode count.")
    selected = (
        [int(value) for value in seeds.split(",")]
        if seeds
        else list(range(seed, seed + count))
    )
    if min(selected) < 0 or len(set(selected)) != len(selected):
        raise ValueError("Use distinct nonnegative seeds.")
    jobs = ((i, 1, run) for i in selected)
    results = list(collect.starmap(jobs, return_exceptions=True))
    for i, result in zip(selected, results, strict=True):
        print(f"Seed {i}: {result}", flush=True)
    if any(isinstance(result, Exception) for result in results):
        raise RuntimeError("One or more episodes failed. See the seed results.")
