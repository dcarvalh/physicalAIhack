# Record and export demonstrations

Keep the raw files. Each file contains one demonstration. A pick-only recording ends with the observation at presentation and a repeated hold target. A full recording continues through placement. Record each observation before sending its action. The action in that row is the target sent to the follower. End the pick stage at the inspection pose. Start the place stage when the destination is available.

## Capture

The recorder requires NumPy and h5py. Create an `Episode(output_dir, metadata)` from `record.py`. Supply `source`, `brick_color`, `plate_color`, and an integer `fps`. Include other settings as JSON values. For example, include the random seed for a simulation or the camera serial numbers for a physical station.

Call `add(stage, state, action, images, timestamp, truth=None)` once per control step. For a pick-only episode, set metadata `task="pick"` and supply only `pick` frames. For a full transfer, supply `pick` frames followed by `place` frames. Use one clock for both stages. Call `finish()` to publish a successful episode and get its path. Call `abort()` to discard an attempt.

The recorder appends each frame to an HDF5 file with lossless LZF compression. A successful finish renames the file to `episode-<id>.h5`. An interrupted run can leave a `.partial` file. The exporter reads only complete files.

| HDF5 field | Stored value |
| --- | --- |
| Root attributes | `metadata` as JSON, `format_version` = 1, and `pick_frames` as the number of pick rows |
| `timestamp` | One float64 capture time in seconds per row, strictly increasing |
| `state`, `action` | Two float32 arrays with six joint positions per row |
| `side_rgb`, `overhead_rgb`, `wrist_rgb` | One uint8 image per recorded view per row in height, width, RGB order |
| `side_depth`, `overhead_depth` | Physical and older simulated recordings contain two float32 depth maps per row in metres, in height, width order. Zero indicates a missing return. |
| `side_mask`, `overhead_mask`, `wrist_mask` | Older simulations can contain uint8 class IDs, one height × width array per RGB camera per row |
| `truth/<row>/<field>` | Optional simulation values or arrays for that row |

The randomized simulation records only `overhead_rgb` and `wrist_rgb`. Export these files together in a separate dataset.

Both joint arrays use the workshop order of shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, and gripper. The five arm joints use the workshop scale from −100 to 100. The gripper uses 0 to 100. The recorder keeps the supplied joint values.

For a simulation with masks, supply all three masks on every frame. Each mask must have the same height and width as its RGB image. An object keeps its ID when its color changes. The HDF5 root attribute `mask_ids` contains the name-to-ID map as JSON.

| Pixel ID | Object |
| --- | --- |
| 0 | Background |
| 1 | Robot |
| 2 | Table |
| 3 | Selected brick (`bricks0`) |
| 4 | First additional brick (`bricks1`) |
| 5 | Destination plate (`plates0`) |
| 6 | Other plate (`plates1`) |
| 7–20 | Additional bricks (`bricks2` through `bricks15`) |

## Local LeRobot export

Run the export in a Python environment with h5py and the LeRobot dataset dependencies. The tested LeRobot revision is `e0d50211ef236143ae867228662b7dfaba554f02` (0.6.2). This revision supports float32 depth images. To prepare a separate export environment from the project root, run these commands while online.

```bash
EXPORT_ENV="$HOME/.venvs/physicalai-export"
python3.12 -m venv "$EXPORT_ENV"
"$EXPORT_ENV/bin/python" -m pip install h5py 'lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git@e0d50211ef236143ae867228662b7dfaba554f02'
```

Set the paths to the raw recordings and a new export directory. The two stages must use the same nominal frame rate and each camera must keep its image size across the export. For mixed frame rates or camera sizes, put each group of raw files in a separate input directory.

```bash
HF_HUB_OFFLINE=1 "$EXPORT_ENV/bin/python" src/data-collect/export_lerobot.py recordings exported
```

Each raw file contributes one episode to `exported/pick`. Only full transfers contribute to `exported/place`. An all-pick collection produces only the pick dataset. The datasets contain the recorded RGB streams and any recorded depth streams under `observation.images.<stream>`. LeRobot embeds lossless PNG and float32 TIFF images in Parquet. Allow free disk space for the raw files, the exported datasets, and temporary images. The capture process holds one step at a time. The LeRobot export also uses memory to assemble each stage.

Read a depth map in metres with the tested LeRobot revision.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

pick = LeRobotDataset("local/pick", root="exported/pick", depth_output_unit="m")
row = pick[0]
print(row["task"], row["observation.images.overhead_depth"].shape)
```

`observation.state` and `action` keep the six workshop joint names. Each row includes the selected colors, the source, and a task instruction. `pair_id` identifies the raw file by its stem. Use it to keep both stages of one demonstration in the same training or test split. `capture_index` identifies the row in that raw file. `capture_time_s` keeps the supplied time. LeRobot adds its own stage-local `frame_index` and `timestamp` at the nominal frame rate. Use the raw file to look up trial settings and optional simulation truth.

## Export simulation masks

The default export uses the RGB and depth streams present in the input. Export RGB-only and RGB-plus-depth recordings in separate directories. To include masks, select a directory in which every raw file contains all three mask streams.

```bash
HF_HUB_OFFLINE=1 "$EXPORT_ENV/bin/python" src/data-collect/export_lerobot.py --include-masks sim-recordings exported-masks
```

In both datasets, `observation.images.side_mask`, `observation.images.overhead_mask`, and `observation.images.wrist_mask` store lossless RGB PNGs. Each of the three channels contains the same ID. Each mask feature in `meta/info.json` includes the ID map in `info.mask_ids`. The LeRobot reader converts each byte to a float in the range 0 to 1. Read the original IDs before image transforms or interpolation.

```python
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

pick = LeRobotDataset("local/pick", root="exported-masks/pick")
mask = pick[0]["observation.images.side_mask"]
ids = (mask[0] * 255).round().to(torch.uint8)  # Height × width, IDs 0 through 20
```
