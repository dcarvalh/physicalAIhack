"""Pack the SO-101 MuJoCo model (src/classic/assets/so101) for the dashboard's 3D twin.

    python src/dashboard/build_twin.py      # needs numpy, trimesh, fast-simplification (one-off; output is committed)

Writes src/dashboard/assets/so101/twin.json (body tree, joints, geoms) and twin.bin (decimated meshes:
float32 xyz, then uint32 triangle indices, per mesh). The browser needs only three.js to draw it.
"""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[0] / "classic" / "assets" / "so101"
OUT = HERE / "assets" / "so101"
KEEP = 0.2  # fraction of triangles kept


def floats(s, n=None):
    v = [float(x) for x in (s or "").split()]
    return v if n is None or v else [0.0] * n


def main():
    root = ET.parse(SRC / "so101_new_calib.xml").getroot()
    mats = {m.get("name"): floats(m.get("rgba")) for m in root.iter("material")}
    meshes, blob, offsets = {}, bytearray(), {}

    def mesh(name):
        if name not in offsets:
            m = trimesh.load(SRC / "assets" / f"{name}.stl", force="mesh")
            v, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32), 1 - KEEP)
            v, f = v.astype("<f4"), f.astype("<u4")
            offsets[name] = {"v_off": len(blob), "v_n": len(v), "i_off": len(blob) + v.nbytes, "i_n": f.size}
            blob.extend(v.tobytes()); blob.extend(f.tobytes())
        return name

    def body(b):
        j = b.find("joint")
        d = {"name": b.get("name"), "pos": floats(b.get("pos"), 3), "quat": floats(b.get("quat")) or [1, 0, 0, 0],
             "joint": None if j is None else {"name": j.get("name"), "axis": floats(j.get("axis")) or [0, 0, 1],
                                             "range": floats(j.get("range"))},
             "geoms": [], "children": []}
        for g in b.findall("geom"):
            if g.get("type") == "mesh" and g.get("class") == "visual":
                d["geoms"].append({"mesh": mesh(g.get("mesh")), "pos": floats(g.get("pos"), 3),
                                   "quat": floats(g.get("quat")) or [1, 0, 0, 0], "rgba": mats.get(g.get("material"), [1, 1, 1, 1])})
        d["children"] = [body(c) for c in b.findall("body")]
        return d

    tree = body(root.find("worldbody").find("body"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "twin.bin").write_bytes(bytes(blob))
    (OUT / "twin.json").write_text(json.dumps({"source": "src/classic/assets/so101/so101_new_calib.xml (Apache-2.0, see LICENSE there)",
                                               "keep": KEEP, "meshes": offsets, "root": tree}))
    shutil.copy2(HERE.parents[0] / "vla" / "poses.json", OUT / "poses.json")  # real station poses place the plates
    print(f"{len(offsets)} meshes, {len(blob) / 1e6:.2f} MB -> {OUT}")


if __name__ == "__main__":
    main()
