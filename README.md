# physicalAIhack

> **MVP, 5 Dec 2026, 20:01 (tag `mvp-v1`): the SO-101 sorts bricks correctly.** 3 bricks, 3 right: two good bricks to green, a marked one to blue. The brick-masked PatchCore score fixed the false defects. Results, models and how to run it: **[docs/MVP_20261205.md](docs/MVP_20261205.md)**.

> **5 Dec 2026, 19:30: the SO-101 sorts bricks on its own.** Learned pick → PatchCore inspection → learned place, end to end on the real arm, in one program. The loop works; the inspection still calls good bricks defective (it reacts to the gripper). Results, how to run it and what to fix next: **[docs/MILESTONE_20261205_SORT_LOOP.md](docs/MILESTONE_20261205_SORT_LOOP.md)**. Run it: `python3 src/vla/sort_master.py` (see `CLAUDE.md`, "Sort cycle").

For the classic station, use `uv` to create a virtual environment and install the project from the repository root. Use Python 3.12 if you plan to connect the physical station.

```bash
uv venv --python 3.12
uv pip install -e .
.venv/bin/python -m classic
```

- [src/classic](src/classic/README.md) contains the MuJoCo simulation, camera calibration tool, station configuration, hardware adapter, and runtime meshes.
- [src/data-collect](src/data-collect/README.md) contains the Isaac Sim demonstration collector. Use the Docker image and Python interpreter in its setup guide.
- [assets](assets/) contains additional STL and USD scene assets for use in other tools.
- [Hackathon setup guide](docs/ERH2026_SETUP.md) covers the wider Physical AI Studio workflow.
- [Sort cycle control-loop plan](https://claude.ai/artifact/EwiEoJZmpY2aDD7ZwajE3E) explains how one program runs pick, inspect and place on the physicalai `RobotRuntime` (source: [docs/control-loop-plan.html](docs/control-loop-plan.html)). How the place model was run on the arm: [docs/PLACE_RUN_HANDOFF.md](docs/PLACE_RUN_HANDOFF.md).
