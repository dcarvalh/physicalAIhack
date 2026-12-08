# Running the robot

This is how we ran it on our station. Poses, crop boxes, USB serials and calibrations are specific to our table, so
expect to redo them on yours.

## What you need

- An SO-101 follower arm, plus a leader arm to record demonstrations
- Two RealSense D415 cameras (overhead and side) and a wrist camera
- An Intel Core Ultra laptop running Linux, with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio)
  installed in `~/physical-ai-studio`. The loop uses its Python environment.
- Trained models. Ours are not published. [How we made them](../src/vla/README.md#how-the-models-were-made) ·
  [the detector](../src/vision/README.md)

Model names and paths are in `config/models/pick.toml`, `place.toml` and `detector.toml`.

## Start

```bash
./sort --list             # models per part (* = default, MISSING = folder not found)
./sort                    # dry run: checks Python, models, arm and cameras; nothing moves
./sort --real --bricks 3  # stop after 3 placed bricks
./sort --real             # sort until stopped
./sort --real --pick hand # no pick model: you hand each brick in
```

**With `--real` the arm moves as soon as the checks pass.** It rises, glides to its start pose, locks the camera
exposure and begins. `./sort --help` lists every option.

## Stop

| | How | What happens |
|---|---|---|
| **Stop** | Ctrl+C once, or `./sort --stop` | the gripper opens where it is (a held brick drops), then the arm glides to its start pose |
| **Emergency stop** | Ctrl+C twice, or `./sort --estop` | the arm freezes where it is, motors on |
| **Quit** | Ctrl+C three times | the program ends at once |
| **Nothing responds** | unplug the arm's power | the arm goes limp |

## Watch

`--real` opens the [dashboard](../src/dashboard/README.md) at http://localhost:8765. Logs and photos go to
`runs/sort/<time>_<models>/`.

## More

- [How the parts talk to each other](interfaces.md)
- [Physical AI Studio bugs and workarounds](studio-bugs.md). Read the first one before running a model through
  Studio: it can swap the two arms.
- [Arm calibrations](../calibrations/stable/README.md)
