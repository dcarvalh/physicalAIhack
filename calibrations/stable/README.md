# Stable SO-101 calibrations (2026-12-05)

Known-good LeRobot calibration files for the team's SO-101 arms. **Do not recalibrate after demos are recorded** — restore from here instead.

| File | Arm | LeRobot id | USB serial |
|---|---|---|---|
| `so101_follower.json` | Follower | `follower` | 5B8E115559 |
| `so101_leader.json` | Leader | `leader` | 5C93149332 |

Source: exported from Physical AI Studio (`SO101 Follower-calibration.json`, `SO101 Leader-calibration(new).json`). The leader file is the re-done calibration after the wrist_flex fix (range 902–3226).

The [SAGE recorder](../../src/data-collect/SAGE-GAPONET.md#record-on-the-robot-station) uses these files directly with `--stable-station`. It matches USB serials through `/dev/serial/by-id`.

Restore into LeRobot's cache:

```bash
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader
cp calibrations/stable/so101_follower.json ~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json
cp calibrations/stable/so101_leader.json  ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/leader.json
```
