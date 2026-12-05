"""Check an OpenVINO IR before copying it to the Intel laptop (runs on any OS, only needs `openvino` + `numpy`).

  python src/vision/check_ir.py models/patchcore/model.xml [--size 256] [--device CPU] [--laptop-ov 2026.5]

Checks: the IR's OpenVINO version (must not be newer than the laptop's), a static 1x3xSxS input (the NPU needs it),
FP16 weights, and one inference with a random input. Exit code 1 if a check fails.
On the laptop, run it again with --device NPU and --device GPU to check the compile there.
"""
import argparse
import re
import sys
import time

import numpy as np
import openvino as ov


def ver(s: str) -> tuple:
    return tuple(int(p) for p in s.split("-")[0].split(".")[:2] if p.isdigit())


def ir_version(xml: str) -> str:
    """OpenVINO version that wrote the IR (stored near the end of the .xml)."""
    with open(xml, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 65536))
        tail = f.read().decode("utf-8", "ignore")
    hit = re.search(r'(?:name="OpenVINO Runtime" value|<Runtime_version value)="([^"]+)"', tail)
    return hit.group(1) if hit else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--laptop-ov", help="OpenVINO version on the laptop, e.g. 2026.5")
    a = ap.parse_args()
    ok = True

    core = ov.Core()
    m = core.read_model(a.xml)
    made_with = ir_version(a.xml)
    print(f"IR written by OpenVINO {made_with}; this machine runs {ov.__version__}")
    if a.laptop_ov and made_with != "unknown" and ver(made_with) > ver(a.laptop_ov):
        print(f"FAIL: IR is newer than the laptop's OpenVINO {a.laptop_ov}. Re-export with openvino=={a.laptop_ov}.*")
        ok = False

    for i in m.inputs:
        print(f"input  {i.get_any_name()}: {i.get_partial_shape()} {i.get_element_type()}")
    want = [1, 3, a.size, a.size]
    shape = m.inputs[0].get_partial_shape()
    if shape.is_dynamic or [d.get_length() for d in shape] != want:
        print(f"FAIL: input 0 must be static {want} for the NPU (the inspector reshapes, but a baked-in static shape is safer)")
        ok = False
    for o in m.outputs:
        print(f"output {o.get_any_name() if o.get_names() else '?'}: {o.get_partial_shape()} {o.get_element_type()}")

    consts = [n for n in m.get_ops() if n.get_type_name() == "Constant" and n.get_output_size()]
    n16 = sum(n.get_output_element_type(0) == ov.Type.f16 for n in consts)
    n32 = sum(n.get_output_element_type(0) == ov.Type.f32 for n in consts)
    print(f"weights: {n16} f16 constants, {n32} f32 constants")
    if n16 == 0 and n32 > 0:
        print("WARN: no FP16 weights. Save with ov.save_model(model, path) (compress_to_fp16=True is the default)")

    try:
        if shape.is_dynamic:
            m.reshape({m.inputs[0]: want})
        cm = core.compile_model(m, a.device, {"PERFORMANCE_HINT": "LATENCY"})
        x = np.random.rand(*want).astype(np.float32)
        cm(x)  # warm-up
        t = time.perf_counter()
        out = cm(x)
        dt = (time.perf_counter() - t) * 1000
        print(f"{a.device} inference ok in {dt:.1f} ms; outputs " +
              ", ".join(f"{tuple(v.shape)}" for v in out.values()))
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: compile/infer on {a.device}: {e}")
        ok = False

    print("OK" if ok else "NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
