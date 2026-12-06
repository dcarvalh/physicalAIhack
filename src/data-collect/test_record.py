"""Check the episode boundary and read each exported stream through LeRobot."""

import json

import h5py
import numpy as np
import pytest
from record import Episode


def episode(root, **settings):
    return Episode(
        root,
        {
            "source": "sim",
            "brick_color": "red",
            "plate_color": "blue",
            "fps": 20,
            "seed": 71,
            **settings,
        },
    )


def images_for(index):
    rgb = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3) + index
    depth = np.arange(48, dtype=np.float32).reshape(6, 8) / 47 + index
    depth[0, 0] = 0.0
    images = {
        "side_rgb": rgb,
        "overhead_rgb": rgb + 1,
        "wrist_rgb": rgb + 2,
        "side_depth": depth,
        "overhead_depth": depth + 1,
    }
    return images


def add(writer, stage, index, **changes):
    args = {
        "state": np.arange(6, dtype=np.float32) + index,
        "action": np.arange(6, dtype=np.float32) + 10 + index,
        "images": images_for(index),
        "timestamp": 3.12 + index * 0.051,
    }
    writer.add(stage, **(args | changes))


def test_publish_complete_pair_with_sparse_truth(tmp_path):
    writer = episode(tmp_path)
    add(writer, "pick", 0)
    add(writer, "pick", 1, truth={"brick_xyz": np.array([1.0, 2.0, 3.0])})
    assert list(tmp_path.glob("*.h5")) == []
    add(writer, "place", 2)
    result = writer.finish()
    with h5py.File(result) as data:
        assert json.loads(data.attrs["metadata"])["seed"] == 71
        assert data.attrs["pick_frames"] == 2
        np.testing.assert_array_equal(data["truth/1/brick_xyz"][:], [1, 2, 3])
        np.testing.assert_array_equal(data["action"][:, 0], [10, 11, 12])
        assert data["side_depth"].dtype == np.float32
        assert data["overhead_depth"][2, 5, 7] == 4.0
        assert data["wrist_rgb"][1, 0, 0, 0] == 3


def test_abort_incomplete_episode(tmp_path):
    writer = episode(tmp_path)
    add(writer, "pick", 0)
    with pytest.raises(ValueError):
        writer.finish()
    writer.abort()
    assert list(tmp_path.iterdir()) == []


def test_bad_frame_does_not_change_phase_or_leave_partial_row(tmp_path):
    writer = episode(tmp_path)
    for stage, index, changes in [
        ("place", 0, {}),
        ("pick", 0, {"images": {}}),
    ]:
        with pytest.raises(ValueError):
            add(writer, stage, index, **changes)
    add(writer, "pick", 0)
    with pytest.raises(ValueError):
        add(writer, "place", 0)
    add(writer, "place", 1)
    with pytest.raises(ValueError):
        add(writer, "pick", 2)
    with h5py.File(writer.finish()) as data:
        assert all(
            len(value) == 2
            for value in data.values()
            if isinstance(value, h5py.Dataset)
        )


def test_offline_export_reads_both_phases_with_aligned_labels_and_pixels(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    writer = episode(tmp_path / "raw")
    add(writer, "pick", 0)
    add(writer, "pick", 1)
    add(writer, "place", 2)
    path = writer.finish()
    from export_lerobot import export
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    export(tmp_path / "raw", tmp_path / "out")
    for stage, size, last in [("pick", 2, 1), ("place", 1, 2)]:
        ds = LeRobotDataset(
            f"local/{stage}", root=tmp_path / "out" / stage, depth_output_unit="m"
        )
        assert len(ds) == size
        row = ds[size - 1]
        assert row["source"] == "sim"
        assert row["brick_color"] == "red"
        assert row["plate_color"] == "blue"
        assert row["pair_id"] == path.stem
        assert row["capture_index"].item() == last
        assert row["capture_time_s"].item() == pytest.approx(3.12 + last * 0.051)
        assert row["observation.state"][0] == last
        assert row["action"][0] == 10 + last
        assert row["task"] == (
            "Bring the red brick to the inspection point."
            if stage == "pick"
            else "Place the red brick on the blue plate."
        )
        assert row["observation.images.side_rgb"].shape == (3, 6, 8)
        assert row["observation.images.wrist_rgb"][0, 0, 0].item() == pytest.approx(
            (2 + last) / 255
        )
        assert row["observation.images.side_depth"][0, 0, 0].item() == 0.0
        assert row["observation.images.overhead_depth"].shape == (1, 6, 8)
        assert (
            row["observation.images.overhead_depth"][0, 3, 4].item()
            == np.float32(28 / 47 + last) + 1
        )

    with pytest.raises(FileExistsError):
        export(tmp_path / "raw", tmp_path / "out")


def test_mixed_frame_rates_do_not_publish_partial_export(tmp_path):
    from export_lerobot import export

    for fps in (15, 30):
        writer = episode(tmp_path / "raw", fps=fps)
        add(writer, "pick", 0)
        add(writer, "place", 1)
        writer.finish()
    with pytest.raises(ValueError, match="Frame rate"):
        export(tmp_path / "raw", tmp_path / "out")
    assert set(tmp_path.iterdir()) == {tmp_path / "raw"}


def masks_for(index):
    grid = np.arange(48, dtype=np.uint8).reshape(6, 8)
    return {
        "side_mask": (grid + index) % 7,
        "overhead_mask": (grid + index + 2) % 7,
        "wrist_mask": (grid + index + 4) % 7,
    }


def save_pair(root, source, masked):
    writer = episode(root, source=source)
    for index, stage in enumerate(("pick", "place")):
        images = images_for(index)
        if masked:
            images.update(masks_for(index))
        add(writer, stage, index, images=images)
    return writer.finish()


def test_mask_set_and_pixels_stay_aligned_in_each_episode(tmp_path):
    writer = episode(tmp_path)
    images = images_for(0) | masks_for(0)
    add(writer, "pick", 0, images=images)
    for invalid in (
        images_for(1),
        {name: image for name, image in images.items() if name != "wrist_mask"},
        images | {"wrist_mask": np.zeros((8, 6), dtype=np.uint8)},
        images | {"side_mask": np.full((6, 8), 21, dtype=np.uint8)},
        images | {"overhead_mask": np.zeros((6, 8), dtype=np.float32)},
        images | {"wrist_depth": np.zeros((6, 8), dtype=np.float32)},
    ):
        with pytest.raises(ValueError):
            add(writer, "place", 1, images=invalid)
    add(writer, "place", 1, images=images_for(1) | masks_for(1))
    with h5py.File(writer.finish()) as data:
        assert json.loads(data.attrs["mask_ids"]) == {
            "background": 0,
            "robot": 1,
            "table": 2,
            "bricks0": 3,
            "bricks1": 4,
            "plates0": 5,
            "plates1": 6,
            **{f"bricks{i}": i + 5 for i in range(2, 16)},
        }
        assert "wrist_depth" not in data
        for index in range(2):
            for name, expected in masks_for(index).items():
                assert data[name].dtype == np.uint8
                np.testing.assert_array_equal(data[name][index], expected)

    writer = episode(tmp_path, source="real")
    add(writer, "pick", 0)
    with pytest.raises(ValueError):
        add(writer, "place", 1, images=images)
    add(writer, "place", 1)
    with h5py.File(writer.finish()) as data:
        assert not set(masks_for(0)).intersection(data)


def test_include_masks_cli_round_trip_for_each_camera_and_stage(tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    raw = tmp_path / "raw"
    path = save_pair(raw, "sim", True)
    output = tmp_path / "with-masks"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("export_lerobot.py")),
            "--include-masks",
            str(raw),
            str(output),
        ],
        check=True,
    )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for index, stage in enumerate(("pick", "place")):
        row = LeRobotDataset(f"local/{stage}", root=output / stage)[0]
        assert row["pair_id"] == path.stem
        assert row["capture_index"].item() == index
        assert "observation.images.wrist_depth" not in row
        for name, expected in masks_for(index).items():
            image = row[f"observation.images.{name}"].numpy()
            ids = np.rint(image * 255).astype(np.uint8)
            np.testing.assert_array_equal(ids, np.stack((expected, expected, expected)))


def test_default_export_accepts_masked_sim_legacy_sim_and_real(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    from export_lerobot import export
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw = tmp_path / "raw"
    pairs = {
        save_pair(raw, src, masked).stem
        for src, masked in (
            ("planner", True),
            ("sim-teleop", False),
            ("real-teleop", False),
        )
    }
    export(raw, tmp_path / "default")
    for stage in ("pick", "place"):
        ds = LeRobotDataset(f"local/{stage}", root=tmp_path / "default" / stage)
        assert not any(key.endswith("_mask") for key in ds.meta.features)
        assert {ds[i]["pair_id"] for i in range(len(ds))} == pairs
    with pytest.raises(ValueError, match="mask"):
        export(raw, tmp_path / "incomplete", include_masks=True)
    assert not (tmp_path / "incomplete").exists()


def test_rgb_only_capture_and_export_schema(tmp_path):
    from export_lerobot import features
    from record import RGB

    writer = episode(tmp_path)
    for i, stage in enumerate(("pick", "place")):
        add(writer, stage, i, images={k: v for k, v in images_for(i).items() if k in RGB})
    with h5py.File(writer.finish()) as data:
        assert set(data) == {"action", "state", "timestamp", *RGB}
        assert {k.split(".")[-1] for k in features(data) if k.startswith("observation.images.")} == set(RGB)


@pytest.mark.parametrize("with_pair", [False, True])
def test_export_pick_only_and_legacy_episodes(tmp_path, monkeypatch, with_pair):
    from export_lerobot import export
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    raw, output = tmp_path / "raw", tmp_path / "export"
    writer = episode(raw, task="pick")
    with pytest.raises(ValueError):
        writer.finish()
    add(writer, "pick", 0)
    with pytest.raises(ValueError, match="pick-only"):
        add(writer, "place", 1)
    add(writer, "pick", 1)
    pick = writer.finish()
    with h5py.File(pick) as data:
        assert json.loads(data.attrs["metadata"])["task"] == "pick"
        assert data.attrs["pick_frames"] == len(data["timestamp"]) == 2

    if with_pair:
        pair = save_pair(raw, "sim", False)
    export(raw, output)
    picked = LeRobotDataset("local/pick", root=output / "pick")
    assert len(picked) == 2 + int(with_pair)
    assert [picked[i]["capture_index"].item() for i in range(len(picked))
            if picked[i]["pair_id"] == pick.stem] == [0, 1]
    if with_pair:
        placed = LeRobotDataset("local/place", root=output / "place")
        assert len(placed) == 1
        assert placed[0]["pair_id"] == pair.stem
    else:
        assert not (output / "place").exists()
