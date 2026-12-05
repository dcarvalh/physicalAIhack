"""Fit PatchCore on good crops (CPU), export a static 1x3xSxS OpenVINO IR, then calibrate the threshold.

    ~/anomalib-env/bin/python -m vision.train_patchcore [--ratio 0.01] [--out models/patchcore]

Reads data/patchcore/{train/good,test/good,test/marked} from vision.prepare. Takes ~5 min on the CPU.
Train on the CPU: Anomalib on the Intel GPU (XPU) page-faulted for Junction teams (Biddy).
--ratio is the coreset ratio: smaller bank = faster on the NPU (Pix: 29 ms, NightShift's big bank: 181 ms).
Based on the team's openvino-tools/export_patchcore.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import config as vconfig


def export_direct(model, out: Path, size: int) -> Path:
    """Fallback when Anomalib's export breaks (Anomalib #3883): torch -> OV with ImageNet norm baked in."""
    import openvino as ov
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    class Scored(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, rgb):
            r = self.net((rgb - mean) / std)
            return r.pred_score, r.anomaly_map

    ovm = ov.convert_model(Scored(model.model.eval()).eval(), example_input=torch.rand(1, 3, size, size),
                           input=[1, 3, size, size])
    ovm.outputs[0].get_tensor().set_names({"pred_score"})
    ovm.outputs[1].get_tensor().set_names({"anomaly_map"})
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(ovm, out / "model.xml")  # FP16 weights by default
    return out / "model.xml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=vconfig.path("data/patchcore"))
    ap.add_argument("--out", type=Path, default=vconfig.path("models/patchcore"))
    ap.add_argument("--ratio", type=float, default=0.01)
    ap.add_argument("--backbone", default="wide_resnet50_2")
    a = ap.parse_args()
    size = int(vconfig.load()["crop"]["size"])

    from anomalib.data import Folder
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    has_bad = any((a.data / "test/marked").glob("*.png"))
    dm = Folder(name="duplo", root=a.data, normal_dir="train/good",
                abnormal_dir="test/marked" if has_bad else None,
                normal_test_dir="test/good" if any((a.data / "test/good").glob("*.png")) else None,
                train_batch_size=8, eval_batch_size=8, num_workers=0, seed=0)
    model = Patchcore(backbone=a.backbone, layers=["layer2", "layer3"], coreset_sampling_ratio=a.ratio,
                      pre_processor=Patchcore.configure_pre_processor(image_size=(size, size)))
    engine = Engine(accelerator="cpu", devices=1, default_root_dir=a.out.parent / ".work")
    engine.fit(model=model, datamodule=dm)
    if has_bad:
        engine.test(model=model, datamodule=dm)
    try:
        xml = Path(engine.export(model=model, export_type=ExportType.OPENVINO, export_root=a.out,
                                 input_size=(size, size), onnx_kwargs={"dynamic_shapes": None}))
        if xml.parent != a.out:  # anomalib nests it (weights/openvino/model.xml): flatten
            for f in xml.parent.glob("model.*"):
                f.replace(a.out / f.name)
            xml = a.out / "model.xml"
    except Exception as e:  # noqa: BLE001
        print("anomalib export failed, using direct conversion:", str(e).splitlines()[0])
        xml = export_direct(model, a.out, size)
    print("OpenVINO IR:", xml)

    from .calibrate import calibrate
    calibrate(a.out, a.data / "test")


if __name__ == "__main__":
    main()
