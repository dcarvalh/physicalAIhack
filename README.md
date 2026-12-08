# SO-101 brick inspector

**A robot arm that picks up a brick, looks at it from four angles, and sorts it: good or defective.**
Its detector was trained without a single defective brick, and everything runs on one laptop, with no cloud.

🥉 **3rd of 18 teams** at the [Intel Physical AI Challenge](https://luma.com/d3pjvggt), the 2nd European Robotics House
Hackathon (Zürich, 4–6 December 2026). Built in a weekend by team Engineers Without Borders.

<img src="docs/media/sorting.gif" width="480" alt="The arm inspects a clean red brick and puts it on the green plate, then a yellow brick with a black patch and puts it on the blue plate">

*Green plate: good. Blue plate: defective.*

**In short:** about 35 s per brick · 68 bricks placed in 86 tries ([details](#results))

## How it works

```mermaid
flowchart LR
    A["<b>Pick</b><br/>Pi0.5 policy<br/>iGPU"] --> B["<b>Inspect</b><br/>4 wrist angles<br/>PatchCore, NPU + CPU"]
    B -->|good| C["<b>Place</b><br/>green plate<br/>Pi0.5 policy, iGPU"]
    B -->|any view flagged| D["<b>Place</b><br/>blue plate<br/>Pi0.5 policy, iGPU"]
    C --> A
    D --> A
```

1. **Pick.** A vision-language-action model (Pi0.5) gets the overhead and wrist cameras and the text "pick up a brick".
   We fine-tuned it on [our own demonstrations](#getting-the-data).
2. **Inspect.** A script holds the brick in front of a side camera and turns the wrist to four angles. PatchCore, an
   anomaly detector, scores each photo. One flagged view makes the brick a defect.
3. **Place.** A second Pi0.5 model puts the brick down. The verdict only changes its instruction: "place the brick on
   the green plate" or "… blue plate".

<img src="docs/media/crack.gif" width="400" alt="The arm inspects a cracked yellow brick while the dashboard behind it shows the heatmap, then drops it on the blue plate">

*A cracked brick, with the live heatmap on the screen behind.*

**What the camera sees:**

![Three bricks being inspected from four angles, each photo next to its defect heatmap](docs/media/inspection.gif)

*Real photos from our last runs. A heatmap's colours are relative to its own photo, so the score decides, not the red.
[See more bricks, and a few surprises](docs/gallery.md).*

### Getting the data

We moved the black leader arm by hand, and the white arm copied it while the cameras recorded. 103 demonstrations taught
it to pick and 51 to place.

<img src="docs/media/teleop.gif" width="360" alt="Seen from above, a hand moves the black leader arm and the white arm copies it, putting a brick on the blue plate">

## What we learned

- **Teach it "good", not "bad".** Defects are rare and always different, so the detector trained only on 340 photos of
  good bricks. Anything unusual stands out. [How the detector works](src/vision/README.md)
- **Learned where it helps, scripted where it must be exact.** Grasping needs flexibility. Inspection photos need to
  look the same every time.
- **Think while moving.** The next 50 moves are computed while the arm is still doing the last ones, so it never
  stops to wait: 215 ms per chunk before, 0 ms now.
- **Check each chip's answers, not just its speed.** Running the whole detector on the NPU changed 276 of 344
  verdicts, because its 16-bit maths is too coarse for the final search. Splitting it (NPU for features, CPU for the search)
  changed none. [The full story](docs/efficiency/DETECTOR_V5_NPU.md)

## Try it

**Without a robot:** a MuJoCo simulation of the station, with a scripted arm and a mock inspector. It needs Python 3.11+.

```bash
git clone --single-branch https://github.com/dcarvalh/physicalAIhack.git
cd physicalAIhack
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m classic --view      # leave out --view to run without a window
```

**With the robot:** you need an SO-101 arm, three cameras, an Intel Core Ultra laptop and your own trained models.
See [running the robot](docs/running.md).

![The arm at the station, with the bricks and the two plates](docs/media/station.jpg)

```bash
./sort                    # dry run: checks everything, nothing moves
./sort --real --bricks 3  # sort three bricks
./sort --stop             # put the arm back safely
```

## Results

> These numbers come from our run logs. We never did a proper benchmark.

| Final setup, 10 runs on 6 December | |
|---|---|
| Bricks placed | **68 of 86 tries** (7 missed grasps, 8 empty grippers, 3 tries with other objects) |
| Time per brick | **35 s** median (33–47 s) |
| Sorted correctly | **about 56 of 68**, checked by eye in the photos afterwards |
| Detector, offline test | 11 of 11 visible defects caught, 2 of 20 good bricks wrongly rejected |

| What we improved | Before | After |
|---|---|---|
| Pi0.5, one chunk of 50 moves: CPU → iGPU | 10.6 s, 155 J | 183 ms, 5.6 J |
| Same chunk with INT8 weights | 183 ms, 6.5 GB | 142 ms, 3.8 GB |
| Chip energy per brick (one 3-brick run each) | ~820 J | ~365 J |
| Loading a policy, with OpenVINO's model cache | 18 s | 2 s |

Measured on an Intel Core Ultra X9 388H with OpenVINO 2026.5.
[Run by run](docs/efficiency/final_runs/README.md) · [How we measured](docs/efficiency/METHODS.md)

**Known limits:** small marks and marks under the gripper fingers can be missed, some good bricks are rejected, and the setup is
tuned to one table, one light and one kind of brick. The model weights are not published.

## What's in the repo

| Folder | What |
|---|---|
| [src/vla](src/vla/README.md) | the sort loop, arm control, recording and training tools |
| [src/vision](src/vision/README.md) | the defect detector |
| [src/dashboard](src/dashboard/README.md) | live dashboard: cameras, heatmaps, power |
| [src/metrics](src/metrics/README.md) | speed, energy and temperature benchmarks |
| [src/voice](src/voice/README.md) | optional voice that comments on the sorting |
| [src/classic](src/classic/README.md) | MuJoCo simulation with classical vision and motion planning |
| [src/data-collect](src/data-collect/README.md) | Isaac Sim station that generates training data |
| [docs/gallery](docs/gallery.md) | what the robot saw: catches, mistakes and extras |
| [docs/how-we-worked](docs/how-we-worked/README.md) | how four people and their AI agents shared one repo |
| [docs/pitch](docs/pitch/Brick-inspection.pdf) | our pitch deck |

The final robot loop doesn't use the two simulation folders. The tag `hackathon-final` is the repo exactly as it was
when the hackathon ended.

## Team

Team **Engineers Without Borders** (just our team name, not the organisation):
[David Carvalho](https://github.com/dcarvalh), [Michał Wójcik](https://github.com/Wojcik98),
[Peter Kernohan](https://github.com/peterk05) and [Mike Zervas](https://github.com/mikez3).

Thanks to Intel, European Robotics House, Modal and the organisers.

## License

[Apache 2.0](LICENSE): use it however you like, just keep the license and credit. Third-party parts are listed in [NOTICE](NOTICE).
