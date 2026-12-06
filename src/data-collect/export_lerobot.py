"""Export each stage to a local LeRobot dataset with lossless camera images."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from record import DEPTH, JOINTS, LABELS, MASK_IDS, MASKS, RGB


def features(data, include_masks=False):
    spec = {
        key: {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
        for key in ("observation.state", "action")
    }
    for key in (*LABELS, "pair_id"):
        spec[key] = {"dtype": "string", "shape": (1,), "names": None}
    for key, dtype in (("capture_time_s", "float64"), ("capture_index", "int64")):
        spec[key] = {"dtype": dtype, "shape": (1,), "names": None}
    rgb = RGB if "side_rgb" in data else ("overhead_rgb", "wrist_rgb")
    streams = rgb + (DEPTH if any(name in data for name in DEPTH) else ())
    if include_masks:
        for name, rgb_name in zip(MASKS, RGB, strict=True):
            if name not in data:
                raise ValueError(f"Missing mask {name} in {data.filename}.")
            mask = data[name]
            if mask.dtype != np.uint8 or mask.shape != data[rgb_name].shape[:-1]:
                raise ValueError(
                    f"Invalid mask size or dtype for {name} in {data.filename}."
                )
        streams += MASKS
    for name in streams:
        height, width = data[name].shape[1:3]
        channels = 1 if name in DEPTH else 3
        camera = {
            "dtype": "image",
            "shape": (channels, height, width),
            "names": ["channels", "height", "width"],
        }
        if name in DEPTH:
            camera["info"] = {"is_depth_map": True, "depth_unit": "m"}
        if name in MASKS:
            camera["info"] = {"mask_ids": MASK_IDS}
        spec[f"observation.images.{name}"] = camera
    return spec


def add_stage(dataset, data, path, stage, settings, include_masks):
    split = int(data.attrs["pick_frames"])
    indices = range(split) if stage == "pick" else range(split, len(data["timestamp"]))
    brick = settings["brick_color"].replace("_", " ")
    plate = settings["plate_color"].replace("_", " ")
    task = (
        f"Bring the {brick} brick to the inspection point."
        if stage == "pick"
        else f"Place the {brick} brick on the {plate} plate."
    )
    for index in indices:
        frame = {name: settings[name] for name in LABELS}
        frame.update(
            {
                "pair_id": path.stem,
                "task": task,
                "capture_time_s": np.array(
                    [data["timestamp"][index]], dtype=np.float64
                ),
                "capture_index": np.array([index], dtype=np.int64),
                "observation.state": data["state"][index],
                "action": data["action"][index],
            }
        )
        for name in RGB:
            if name not in data:
                continue
            frame[f"observation.images.{name}"] = data[name][index].transpose(2, 0, 1)
        for name in DEPTH:
            if name in data:
                frame[f"observation.images.{name}"] = data[name][index][None, :, :]
        if include_masks:
            for name in MASKS:
                mask = data[name][index]
                frame[f"observation.images.{name}"] = np.broadcast_to(
                    mask, (3, *mask.shape)
                )
        dataset.add_frame(frame)
    dataset.save_episode()


def export(source, output, *, include_masks=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    paths = sorted(Path(source).glob("episode-*.h5"))
    if not paths:
        raise ValueError(f"No complete episode files in {source}.")
    spec = fps = None
    stage_paths = {"pick": paths, "place": []}
    for path in paths:
        with h5py.File(path) as data:
            settings = json.loads(data.attrs["metadata"])
            file_spec = features(data, include_masks)
            if spec is None:
                spec, fps = file_spec, settings["fps"]
            if file_spec != spec or settings["fps"] != fps:
                raise ValueError(f"Frame rate or camera shape differs in {path}.")
            total = len(data["timestamp"])
            split = int(data.attrs["pick_frames"])
            if not 0 < split <= total or (split == total) != (settings.get("task") == "pick"):
                raise ValueError(f"The pick frame count does not match the task in {path}.")
            if split < total:
                stage_paths["place"].append(path)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as temp:
        root = Path(temp)
        for stage, sources in stage_paths.items():
            if not sources:
                continue
            dataset = LeRobotDataset.create(
                f"local/{stage}",
                fps=fps,
                features=spec,
                root=root / stage,
                robot_type="so101_follower",
                use_videos=False,
            )
            try:
                for path in sources:
                    with h5py.File(path) as data:
                        settings = json.loads(data.attrs["metadata"])
                        add_stage(dataset, data, path, stage, settings, include_masks)
            finally:
                dataset.finalize()
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory with complete episode files"
    )
    parser.add_argument("output", type=Path, help="New directory for the stage datasets")
    parser.add_argument(
        "--include-masks", action="store_true", help="Export all three simulation masks"
    )
    args = parser.parse_args()
    export(args.source, args.output, include_masks=args.include_masks)
