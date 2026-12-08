# OpenVINO benchmark_app (2026-12-06 04:57)

Latency hint, 15 s per run. Made by `src/metrics/ov_benchmark_app.py`.

| Model | Device | Median ms | Avg ms | Min ms | Max ms | FPS |
|---|---|---|---|---|---|---|
| patchcore/model.xml | CPU | 64.72 | 63.62 | 35.97 | 84.93 | 15.68 |
| patchcore/model.xml | GPU | 12.46 | 12.83 | 8.18 | 19.4 | 77.66 |
| patchcore/model.xml | NPU | 28.9 | 29.22 | 27.58 | 54.17 | 34.02 |

Commands (copy to reproduce):

```bash
benchmark_app -m /home/intel/physicalAIhack/models/patchcore/model.xml -d CPU -hint latency -t 15 -shape [1,3,256,256]
benchmark_app -m /home/intel/physicalAIhack/models/patchcore/model.xml -d GPU -hint latency -t 15 -shape [1,3,256,256] -infer_precision f32
benchmark_app -m /home/intel/physicalAIhack/models/patchcore/model.xml -d NPU -hint latency -t 15 -shape [1,3,256,256]
```
