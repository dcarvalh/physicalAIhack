# SO-101 brick inspector

**A robot arm that picks up a brick, looks at it from four angles, and sorts it: good or defective.**
Its detector was trained without a single defective brick, and everything runs on one laptop, with no cloud.

🥉 **3rd of 18 teams** at the [Intel Physical AI Challenge](https://luma.com/d3pjvggt), the 2nd European Robotics House
Hackathon (Zürich, 4–6 December 2026). Built in a weekend by team Engineers Without Borders.

<img src="docs/media/sorting.gif" width="480" alt="The arm inspects a clean red brick and puts it on the green plate, then a yellow brick with a black patch and puts it on the blue plate">

*Green plate: good. Blue plate: defective.*

**[Visit the website](https://dcarvalh.github.io/physicalAIhack/)** for the full story, and try to beat the robot at spotting defects.

**In short:** about 35 s per brick · 68 bricks placed in 86 tries ([details](#results))

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/how-it-works-dark.svg">
  <img src="docs/media/how-it-works.svg" width="760" alt="Pick one brick with Pi0.5 on the iGPU, inspect it from 4 wrist angles with PatchCore on the NPU and CPU, then place it on the green or blue plate with Pi0.5 on the iGPU">
</picture>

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

*Real photos from our last runs. Each heatmap has its own colour scale, so red alone doesn't mean a defect. The score decides.
[See more bricks, and a few surprises](docs/gallery.md).*

### Getting the data

We moved the black leader arm by hand, and the white arm copied it while the cameras recorded. We recorded
103 demonstrations of picking and 51 of placing.

| Picking | Placing |
|---|---|
| <img src="docs/media/teleop-pick.gif" width="360" alt="Seen from above, a hand moves the black leader arm and the white arm copies it, picking up an orange brick"> | <img src="docs/media/teleop.gif" width="360" alt="Seen from above, a hand moves the black leader arm and the white arm copies it, putting a brick on the blue plate"> |

## Choices we made

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/logic-dark.svg">
  <img src="docs/media/logic.svg" width="660" alt="Flow: a Pi0.5 VLA picks the brick; a script checks the gripper holds it, else picks again; a script shows it to the side camera at 4 wrist angles, the same pose every time; PatchCore scores the 4 photos; a script checks for a defect and sends the prompt 'green plate' or 'blue plate' to a second Pi0.5 VLA, which places it. VLAs run on the iGPU, scripts on the CPU, PatchCore on the NPU and CPU, all on one Intel Core Ultra X9 388H.">
</picture>

- **The inspection model only saw perfect bricks.** It was trained on 340 photos of bricks without defects, so anything
  that looks different stands out. [How the detector works](src/vision/README.md)
- **A VLA for picking and placing.** The brick can be anywhere on the table and never lands in the gripper the same way
  twice. A VLA predicts its moves from what the cameras see, so it can adapt. It isn't deterministic like a
  script, and here that's fine.
- **A script for the inspection.** The arm has to stop in exactly the same positions every time, so that the brick is
  cropped correctly in every photo.
- **Predicting the next moves early.** The model plans 50 moves at a time. It works out the next 50 while the arm is
  still doing the current ones. Before, the arm paused for 215 ms between plans. Now there is no pause.
- **Pi0.5 for smoother moves.** We also trained SmolVLA, a much smaller VLA. It needed less than half the time
  per prediction, but the arm was more jittery.
- **Leveraging the Intel laptop.** With OpenVINO, each part runs on the chip that suits it:
  - **iGPU:** Pi0.5. One prediction takes 0.14 s with compressed (INT8) weights. On the CPU it took 10.6 s before compressing.
  - **NPU:** the heavy part of the detector, which finds the features in each photo.
  - **CPU:** the detector's last step, which needs more precision than the NPU's 16-bit maths.
    [The full story](docs/efficiency/DETECTOR_V5_NPU.md)

## Running it

You need an SO-101 arm, three cameras, an Intel Core Ultra laptop and trained models. Our pick model is on
[Hugging Face](https://huggingface.co/so101-brick-inspector/pi05-pick); for placing, you need to train your own.
See [running the robot](docs/running.md).

![The arm at the station, with the bricks and the two plates](docs/media/station.jpg)

```bash
./sort                    # dry run: checks everything, nothing moves
./sort --real --bricks 3  # sort three bricks
./sort --stop             # put the arm back safely
```

## Results

> These numbers come from our run logs. A proper benchmark would take something like 1,000 bricks. At 35 s each, that's
> almost 10 hours of watching a robot play with toy bricks, and we only had a weekend.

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
tuned to one table, one light and one kind of brick. Our final pick model is on [Hugging Face](https://huggingface.co/so101-brick-inspector/pi05-pick).

## What's in the repo

| Folder | What |
|---|---|
| [src/vla](src/vla/README.md) | the sort loop, arm control, recording and training tools |
| [src/vision](src/vision/README.md) | the defect detector |
| [src/dashboard](src/dashboard/README.md) | live dashboard: cameras, heatmaps, power |
| [src/metrics](src/metrics/README.md) | speed, energy and temperature benchmarks |
| [src/voice](src/voice/README.md) | optional voice that comments on the sorting |
| [src/data-collect](src/data-collect/README.md) | Isaac Sim station that generates training data |
| [site](site) | the [website](https://dcarvalh.github.io/physicalAIhack/) |
| [docs/gallery](docs/gallery.md) | what the robot saw: catches, mistakes and extras |
| [docs/how-we-worked](docs/how-we-worked/README.md) | how four people and their AI agents shared one repo |
| [docs/pitch](docs/pitch/Brick-inspection.pdf) | our pitch deck |

The final models only use real demonstrations, so the robot doesn't need the Isaac Sim code. The tag `hackathon-final`
is the repo exactly as it was when the hackathon ended.

## Team

Team **Engineers Without Borders** (no link to the organisation of the same name):
[David Carvalho](https://github.com/dcarvalh), [Michał Wójcik](https://github.com/Wojcik98),
[Peter Kernohan](https://github.com/peterk05) and [Michalis Zervas](https://github.com/mikez3).

Thanks to Intel, European Robotics House, Ignite Next, Modal and the organisers.

## License

[Apache 2.0](LICENSE): use it however you like, just keep the license and credit. Third-party parts are listed in [NOTICE](NOTICE).
