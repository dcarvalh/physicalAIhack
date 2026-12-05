"""Train a YOLO11n classifier on good/defect crops (real + sim) and export it to OpenVINO for the NPU.

    ~/yolo-env/bin/python -m vision.train_yolo [--epochs 30] [--device cpu] [--model yolo11n-cls.pt]

Setup once, in its own env so it can't break Anomalib's:
    python3 -m venv ~/yolo-env && ~/yolo-env/bin/pip install ultralytics openvino

Reads data/yolo_cls/{train,val}/<class>/ from vision.prepare. val is REAL only: train once with and once without
--sim in prepare and compare val accuracy to see whether the Isaac Sim renders help.
Writes models/yolo_cls/{model.xml,model.bin,classifier.json}. If CPU training is slow, run the same command
on a Modal GPU (--device 0) and copy models/yolo_cls back.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from . import config as vconfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=vconfig.path("data/yolo_cls"))
    ap.add_argument("--out", type=Path, default=vconfig.path("models/yolo_cls"))
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    size = int(vconfig.load()["crop"]["size"])

    from ultralytics import YOLO

    model = YOLO(a.model)
    res = model.train(data=str(a.data), imgsz=size, epochs=a.epochs, device=a.device, batch=32,
                      project=str(a.out.parent / ".work"), name="yolo_cls", exist_ok=True,
                      # colour is not a defect: keep hue jitter small so a brick's colour isn't learned away
                      hsv_h=0.01, fliplr=0.5, degrees=10)
    best = Path(res.save_dir) / "weights/best.pt"
    trained = YOLO(str(best))
    exported = Path(trained.export(format="openvino", imgsz=size, half=True, dynamic=False))
    a.out.mkdir(parents=True, exist_ok=True)
    xml = next(exported.glob("*.xml"))
    shutil.copy(xml, a.out / "model.xml")
    shutil.copy(xml.with_suffix(".bin"), a.out / "model.bin")
    names = trained.names
    classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    (a.out / "classifier.json").write_text(json.dumps({"model": "model.xml", "classes": classes,
                                                       "input_size": size}, indent=2))
    print("classes", classes, "->", a.out)
    print("Next: python -m vision.calibrate  (prints the combined PatchCore + YOLO table)")


if __name__ == "__main__":
    main()
