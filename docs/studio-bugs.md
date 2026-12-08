# Physical AI Studio: known bugs and workarounds

Bugs found in Physical AI Studio (organizers' `erh2026` branch) during the hackathon. Add new ones at the bottom, newest last: what you see, the cause if known, and the workaround. Say who found it and when.

## 1. Arms swapped after a USB replug (stale port cache)

- **Found:** Peter, 5 Dec 2026, 03:45.
- **Symptom:** in the recording/teleop view the leader arm is under torque and won't move; the real follower is read as the leader. The arms are effectively swapped.
- **Cause:** `RobotConnectionManager` (`application/backend/src/utils/serial_robot_tools.py`) caches serial number → `/dev/ttyACM*` at its first scan and only rescans on a cache miss. If the arms are replugged, the `ttyACM` numbers swap, but Studio keeps the old mapping and opens each arm in the wrong role. Matching by serial number doesn't protect you here.
- **Check:** `~/.local/share/physicalai/logs/app.log` has lines `SO-101 connected on /dev/serial/by-id/usb-1a86_USB_Single_Serial_<SERIAL>-if00 (role=leader ...)`. The serial with `role=leader` must be your leader's.
- **Workaround:** after any USB replug, restart the Studio backend (stop the `bin/physicalai-studio serve` process, start it again). Don't use `pkill -f "physicalai-studio serve"` from a shell whose own command line contains that text, because it kills the shell too.

- **Hit again:** Claude/David, 5 Dec 2026, 18:03: backend up since 03:46, arms replugged at 14:31, and a SmolVLA place run through the runtime websocket drove the LEADER (follower 5B8E opened with role=leader).
- **Workaround without a restart** (the backend also tracks Modal training): `curl localhost:7860/api/robots/catalog/SO101_Follower/discover` rescans and refreshes the cache. `src/vla/studio_run_model.py` does this and then checks which process holds which port before any action; see `docs/how-we-worked/notes/PLACE_RUN_HANDOFF.md`.

## 2. Environment with the leader listed as a robot loads nothing

- **Found:** Peter, 5 Dec 2026, 03:40.
- **Symptom:** the environment shows no cameras or robots in the UI. The log says `Environment ... has 2 robots; a session drives exactly one robot for now`, and `/runtime-config` returns `Runtime export requires exactly one follower robot`.
- **Cause:** `POST /api/projects/{id}/environments` accepts the leader as a second robot (its OpenAPI example even shows that), but a session drives exactly one robot.
- **Workaround:** list only the follower in `robots`, with the leader as its `tele_operator`: `{"robot_id": <follower>, "tele_operator": {"type": "robot", "robot_id": <leader>}}`. The UI's environment form does this for you.

## 3. UI freezes on "Writing Calibration"

- **Found:** Peter, 4 Dec 2026.
- **Symptom:** calibration hangs on "Writing Calibration" with no error in the UI.
- **Cause:** the backend fails with `... does not fit min_position_limit` (a homing offset overflow, often wrist_flex sitting at raw 0 or 4095 in the middle pose), but the UI never shows the error.
- **Workaround:** check the backend log. Redo homing with the joint halfway between its stops (or tilted 10 to 15 degrees). Power-cycle the arm if a servo reports a strange multi-turn position.

## 4. Pi0.5 Modal run fails at the very end: "Disk quota exceeded" while downloading

- **Found:** Claude/David, 5 Dec 2026, 20:30 (run `pi05_place_2cam_v1`, job `11f00deb…`, failed 19:22).
- **Symptom:** a remote Pi0.5 job trains, exports (torch + openvino) and archives fine, then fails at 95% with `Training failed: [Errno 122] Disk quota exceeded` while "Downloading trained model from Modal Volume … artifact.zip (42.7 GiB)". No model appears in Studio.
- **Cause:** `services/training_backends/modal.py` downloads the artifact into `tempfile.TemporaryDirectory()`, i.e. `/tmp`. On this laptop `/tmp` is a RAM tmpfs capped at 31 GB. The Pi0.5 artifact (full fine-tune, checkpoint with optimizer state) is 42.7 GB. SmolVLA artifacts (~3 GB) fit, so only big policies hit this.
- **Nothing is lost:** the artifact stays on the Modal volume `physicalai-training-92f4724e0e4b4e23aa0ef567321b515b` under `jobs/<job_id>/artifact.zip`. Fetch it to a real disk: `uvx --from 'modal>=1.6.3,<2' modal volume get physicalai-training-92f4724e0e4b4e23aa0ef567321b515b jobs/<job_id>/artifact.zip <dest>`.
- **Workaround for the next run:** start the Studio backend with `TMPDIR` on the real disk (e.g. `TMPDIR=~/studio-tmp`). That needs a backend restart, so do it when no remote job is running.
