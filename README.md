# physicalAIhack

From the repository root, use `uv` to create the shared virtual environment and install the project. Use Python 3.12 if you plan to connect the physical station.

```bash
uv venv --python 3.12
uv pip install -e .
.venv/bin/python -m classic
```

- [src/classic](src/classic/README.md) contains the MuJoCo simulation, camera calibration tool, station configuration, hardware adapter, and runtime meshes.
- [assets](assets/) contains additional STL and USD scene assets for use in other tools.
- [Hackathon setup guide](docs/ERH2026_SETUP.md) covers the wider Physical AI Studio workflow.
