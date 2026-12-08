# The final setup, run by run

All logged runs with the final models (`pi05_v3_int8`, `pi05_v1_int8`, `patchcore_v5`) on 6 December 2026. Each
`.jsonl` file has one line per try.

This is not a benchmark: nobody controlled the bricks or wrote down which ones were really defective.

| Start | Tries | Placed | Called good | Called defect | Missed grasp | Empty gripper | Median s per brick |
|---|---|---|---|---|---|---|---|
| 13:05 | 14 | 11 | 8 | 3 | 3 | 0 | 34.9 |
| 13:16 | 8 | 8 | 5 | 3 | 0 | 0 | 35.9 |
| 13:36 | 16 | 12 | 9 | 3 | 2 | 2 | 35.5 |
| 13:47 | 5 | 5 | 3 | 2 | 0 | 0 | 34.4 |
| 13:54 | 3 | 3 | 2 | 1 | 0 | 0 | 34.8 |
| 16:08 | 15 | 13 | 8 | 5 | 1 | 1 | 34.9 |
| 16:18 | 1 | 1 | 1 | 0 | 0 | 0 | 37.1 |
| 16:24 | 14 | 14 | 8 | 6 | 0 | 0 | 35.7 |
| 16:33 | 8 | 2 | 1 | 1 | 1 | 5 | 36.1 |
| 16:38 | 2 | 0 | 0 | 0 | 0 | 2 | – |
| **Total** | **86** | **69** | **45** | **24** | **7** | **10** | **35.3** |

- **Missed grasp:** the pick timed out without a held brick.
- **Empty gripper:** the arm lifted, but the camera saw no brick, so it tried again.
- **Time per brick** covers placed bricks only.
