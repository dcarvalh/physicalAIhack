"""Write a pick or a pick-and-place episode to a local HDF5 file."""

import json
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np
from so101_joints import JOINTS

RGB = ("side_rgb", "overhead_rgb", "wrist_rgb")
DEPTH = ("side_depth", "overhead_depth")
MASKS = ("side_mask", "overhead_mask", "wrist_mask")
MASK_IDS = {
    "background": 0,
    "robot": 1,
    "table": 2,
    "bricks0": 3,
    "bricks1": 4,
    "plates0": 5,
    "plates1": 6,
    **{f"bricks{i}": i + 5 for i in range(2, 16)},
}
LABELS = ("source", "brick_color", "plate_color")


class Episode:
    """Append one frame at a time. Call finish after success or abort on failure."""

    def __init__(self, output_dir, metadata):
        for name in LABELS:
            if not isinstance(metadata.get(name), str) or not metadata[name].strip():
                raise ValueError(f"Set a nonempty {name} label.")
        fps = metadata.get("fps")
        if type(fps) is not int or fps < 1:
            raise ValueError("Set fps to a positive integer.")
        settings = json.dumps(metadata, allow_nan=False)
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"episode-{uuid4().hex}.h5"
        self._partial = self.path.with_suffix(".partial")
        self._file = h5py.File(self._partial, "x")
        self._file.attrs["metadata"] = settings
        self._file.attrs["format_version"] = 1
        self._columns = {}
        self._size = 0
        self._pick_only = metadata.get("task") == "pick"
        self._pick = 0
        self._last_time = -np.inf

    def add(self, stage, state, action, images, timestamp, truth=None):
        """Append the observation before the action and its capture time in seconds."""
        if not self._file:
            raise ValueError("The episode is closed.")
        if stage not in ("pick", "place"):
            raise ValueError("Use the pick or place stage.")
        if self._pick_only and stage == "place":
            raise ValueError("A pick-only episode accepts only pick frames.")
        if (stage == "place" and self._pick == 0) or (
            stage == "pick" and self._pick < self._size
        ):
            raise ValueError("Record pick frames, then place frames.")
        timestamp = float(timestamp)
        if not np.isfinite(timestamp) or timestamp <= self._last_time:
            raise ValueError("Capture times must be finite and increase.")
        rgb = ("overhead_rgb", "wrist_rgb") if set(images) == {"overhead_rgb", "wrist_rgb"} else RGB
        streams = rgb + (DEPTH if any(name in images for name in DEPTH) else ())
        if set(images).intersection(MASKS):
            streams += MASKS
        if set(images) != set(streams):
            raise ValueError(f"Supply these camera streams: {streams}")
        if self._size and set(images) != self._columns.keys() - {"action", "state", "timestamp"}:
            raise ValueError("Keep the same camera streams for the whole episode.")
        values = {"timestamp": np.float64(timestamp)}
        for name, vector in (("state", state), ("action", action)):
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (6,) or not np.isfinite(vector).all():
                raise ValueError(f"Supply six finite joint values for {name}.")
            values[name] = vector
        for name in streams:
            image = np.asarray(images[name])
            if name in RGB:
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(f"Supply a uint8 H x W x 3 array for {name}.")
            elif name in DEPTH:
                if image.dtype != np.float32 or image.ndim != 2:
                    raise ValueError(
                        f"Supply a float32 H x W array in metres for {name}."
                    )
            else:
                rgb = values[name.replace("_mask", "_rgb")]
                if image.dtype != np.uint8 or image.shape != rgb.shape[:2]:
                    raise ValueError(
                        f"Supply a uint8 array with the RGB image size for {name}."
                    )
                if image.max(initial=0) > max(MASK_IDS.values()):
                    raise ValueError(f"Use mask IDs 0 through {max(MASK_IDS.values())} for {name}.")
            if 0 in image.shape or (
                self._size and image.shape != self._columns[name].shape[1:]
            ):
                raise ValueError(f"The frame shape is empty or changed for {name}.")
            values[name] = image
        truth = {key: np.asarray(value) for key, value in (truth or {}).items()}
        for name, array in truth.items():
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or array.dtype.kind not in "biuf"
            ):
                raise ValueError(
                    "Use an identifier and a real numeric array for each truth field."
                )

        try:
            if self._size == 0:
                if MASKS[0] in images:
                    self._file.attrs["mask_ids"] = json.dumps(MASK_IDS)
                for name, value in values.items():
                    self._columns[name] = self._file.create_dataset(
                        name,
                        shape=(0, *value.shape),
                        maxshape=(None, *value.shape),
                        dtype=value.dtype,
                        chunks=(1, *value.shape),
                        compression="lzf",
                    )
            for name, value in values.items():
                column = self._columns[name]
                column.resize(self._size + 1, axis=0)
                column[self._size] = value
            if truth:
                group = self._file.create_group(f"truth/{self._size}")
                for name, value in truth.items():
                    group.create_dataset(name, data=value)
        except BaseException:
            self.abort()
            raise
        self._size += 1
        self._pick += int(stage == "pick")
        self._last_time = timestamp

    def finish(self):
        """Close the file and publish the completed episode with one rename."""
        if not self._file or self._pick == 0:
            raise ValueError("Finish requires an open episode with pick frames.")
        if not self._pick_only and self._pick == self._size:
            raise ValueError("Finish requires place frames for a pick-and-place episode.")
        self._file.attrs["pick_frames"] = self._pick
        self._file.close()
        self._partial.rename(self.path)
        return self.path

    def abort(self):
        """Discard the open episode. A completed file stays available."""
        self._file.close()
        self._partial.unlink(missing_ok=True)
