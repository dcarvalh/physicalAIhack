# Peter Intel Claude record of work

## 2026-12-04 — LeRobot install on HP OmniBook Ultra (Core Ultra X9 388H, Ubuntu)
- No previous LeRobot install found. Clean install per official guide (huggingface/lerobot docs/source/installation.mdx).
- Miniforge at ~/miniforge3; conda env `lerobot312` (Python 3.12, ffmpeg 7.1.1, git). Current LeRobot requires Python >=3.12, not 3.10.
- `git clone https://github.com/huggingface/lerobot ~/lerobot && pip install -e ".[feetech]"` -> lerobot 0.7.1.
- Use: `source ~/miniforge3/bin/activate lerobot312`
- Note: an unused py3.10 env `lerobot` also exists (failed install); can be deleted.
- Open: serial port needs dialout group (sudo); second arm not yet plugged in; GitHub CLI now logged in as peterk05 (gh in lerobot312 env).
