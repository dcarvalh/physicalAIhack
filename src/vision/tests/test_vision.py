"""Tests with stand-in OpenVINO models (no Anomalib, YOLO or camera needed).

    PYTHONPATH=src python -m unittest -v vision.tests.test_vision
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vision import crop as vcrop
from vision import inspector as vinsp

DC = {"min_confidence": 0.8, "min_margin": 0.2, "defect_classes": ["defect"], "good_class": "good",
      "uncertain_route": "bad"}


class Frame:
    def __init__(self, rgb, intrinsics, origin, axes):
        self.rgb, self.intrinsics, self.origin, self.axes, self.depth = rgb, intrinsics, origin, axes, None


def look_at(eye, target, up):
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)  # optical x = right, y = down
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def stand_in_models(d: Path, size: int) -> None:
    """PatchCore stand-in: score = mean of the red channel; anomaly_map = red channel.
    Classifier stand-in: softmax over [good, defect] with logits (10*(0.5-red), 10*(red-0.5))."""
    import openvino as ov
    from openvino import opset13 as ops

    x = ops.parameter([1, 3, size, size], np.float32, name="images")
    red = ops.gather(x, ops.constant(np.array([0], np.int64)), ops.constant(np.array(1, np.int64)))
    score = ops.reduce_mean(red, ops.constant(np.array([1, 2, 3], np.int64)), keep_dims=False)
    score.output(0).get_tensor().set_names({"pred_score"})
    red.output(0).get_tensor().set_names({"anomaly_map"})
    (d / "patchcore").mkdir(parents=True)
    ov.save_model(ov.Model([score, red], [x], "pc"), d / "patchcore/model.xml")

    y = ops.parameter([1, 3, size, size], np.float32, name="images")
    r = ops.reduce_mean(ops.gather(y, ops.constant(np.array([0], np.int64)), ops.constant(np.array(1, np.int64))),
                        ops.constant(np.array([2, 3], np.int64)), keep_dims=False)  # [1,1]
    logits = ops.concat([ops.multiply(ops.subtract(ops.constant(np.float32(0.5)), r), ops.constant(np.float32(10))),
                         ops.multiply(ops.subtract(r, ops.constant(np.float32(0.5))), ops.constant(np.float32(10)))], 1)
    (d / "yolo_cls").mkdir(parents=True)
    ov.save_model(ov.Model([ops.softmax(logits, 1)], [y], "cls"), d / "yolo_cls/model.xml")
    (d / "yolo_cls/classifier.json").write_text(json.dumps({"model": "model.xml", "classes": ["good", "defect"],
                                                            "input_size": size}))
    (d / "patchcore/metadata.json").write_text(json.dumps({"threshold": 0.5, "uncertain_band": 0.05}))


class TestDecide(unittest.TestCase):
    def test_agree_good(self):
        self.assertEqual(vinsp.decide(0.1, 0.5, 0.05, {"good": 0.95, "defect": 0.05}, DC)[0], "good")

    def test_agree_bad(self):
        self.assertEqual(vinsp.decide(0.9, 0.5, 0.05, {"good": 0.05, "defect": 0.95}, DC)[0], "bad")

    def test_disagree(self):
        self.assertEqual(vinsp.decide(0.9, 0.5, 0.05, {"good": 0.95, "defect": 0.05}, DC)[0], "uncertain")
        self.assertEqual(vinsp.decide(0.1, 0.5, 0.05, {"good": 0.05, "defect": 0.95}, DC)[0], "uncertain")

    def test_band_and_unsure(self):
        self.assertEqual(vinsp.decide(0.52, 0.5, 0.05, {"good": 0.95, "defect": 0.05}, DC)[0], "uncertain")
        self.assertEqual(vinsp.decide(0.1, 0.5, 0.05, {"good": 0.55, "defect": 0.45}, DC)[0], "uncertain")

    def test_patchcore_only(self):
        self.assertEqual(vinsp.decide(0.9, 0.5, 0.0, None, DC)[0], "bad")
        self.assertEqual(vinsp.decide(0.1, 0.5, 0.0, None, DC)[0], "good")


class TestCrop(unittest.TestCase):
    def test_projection_centres_point(self):
        eye, target = np.array([0.60, -0.12, 0.30]), np.array([0.25, -0.015, 0.084])  # classic station.toml
        axes = look_at(eye, target, [0, 0, 1])
        intr = (600.0, 600.0, 319.5, 239.5)
        u, v, z = vcrop.project(target, eye, axes, intr)
        self.assertAlmostEqual(u, 319.5, 3)
        self.assertAlmostEqual(v, 239.5, 3)
        frame = Frame(np.zeros((480, 640, 3), np.uint8), intr, eye, axes)
        x, y, w, h = vcrop.box_for(frame, target, 0.03)
        self.assertEqual(w, h)
        self.assertAlmostEqual(w, 2 * 0.03 * 600 / z, delta=1.5)
        self.assertAlmostEqual(x + w / 2, 319.5, delta=1)

    def test_cut_pads_at_edges(self):
        img = np.full((480, 640, 3), 7, np.uint8)
        out = vcrop.cut(img, (-20, -20, 100, 100), 64)
        self.assertEqual(out.shape, (64, 64, 3))
        self.assertTrue((out == 7).all())


class TestInspectHook(unittest.TestCase):
    def test_end_to_end_with_stand_in_models(self):
        size = 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in_models(tmp, size)
            cfg = {"crop": {"inspection_xyz": [0.25, -0.015, 0.084], "half_size_m": 0.03, "box": [], "size": size},
                   "models": {"patchcore": str(tmp / "patchcore"), "classifier": str(tmp / "yolo_cls"),
                              "device": "NPU"},  # not in CI: must fall back to CPU
                   "decision": {"threshold": 0.3, "uncertain_band": 0.0, **DC},
                   "log": {"dir": str(tmp / "runs"), "save_heatmaps": True}}
            vinsp._INSPECTOR = vinsp.Inspector(cfg)
            self.assertEqual(vinsp._INSPECTOR.threshold, 0.5)  # metadata.json wins over the toml fallback
            eye, target = np.array([0.60, -0.12, 0.30]), np.array([0.25, -0.015, 0.084])
            axes, intr = look_at(eye, target, [0, 0, 1]), (600.0, 600.0, 319.5, 239.5)

            class Brick:
                name = "blue"

            def frame(red):
                img = np.zeros((480, 640, 3), np.uint8)
                img[200:280, 280:360, 0] = red  # brick-sized patch at the image centre
                return Frame(img, intr, eye, axes)

            self.assertEqual(vinsp.inspect(Brick(), frame(0)), "good")
            self.assertEqual(vinsp.inspect(Brick(), frame(255)), "bad")
            self.assertEqual(vinsp.inspect(Brick(), frame(128)), "bad")  # uncertain -> uncertain_route
            lines = (tmp / "runs/decisions.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(s)["outcome"] for s in lines], ["good", "bad", "uncertain"])
            self.assertEqual(len(list((tmp / "runs").glob("*.jpg"))), 3)
            vinsp._INSPECTOR = None


def scene(dot: bool) -> np.ndarray:
    """64x64 RGB crop: grey wall, white gripper on the right, orange brick in the middle, optional blue mark on it."""
    img = np.full((64, 64, 3), 128, np.uint8)
    img[:, 52:] = 255                       # gripper: white, not saturated
    img[16:48, 16:44] = (255, 128, 0)       # brick: orange
    if dot:
        img[28:34, 26:32] = (0, 0, 255)     # mark on the brick
    return img


def stand_in_clamped(d: Path, size: int) -> None:
    """PatchCore stand-in ending in Clamp(0, 1) like Anomalib's export: score = clamp(4 * mean(blue)),
    anomaly_map = blue channel (white gripper and the blue mark light up, the orange brick doesn't)."""
    import openvino as ov
    from openvino import opset13 as ops

    x = ops.parameter([1, 3, size, size], np.float32, name="images")
    blue = ops.gather(x, ops.constant(np.array([2], np.int64)), ops.constant(np.array(1, np.int64)))
    mean = ops.reduce_mean(blue, ops.constant(np.array([1, 2, 3], np.int64)), keep_dims=False)
    score = ops.clamp(ops.multiply(mean, ops.constant(np.float32(4))), 0.0, 1.0)
    score.output(0).get_tensor().set_names({"pred_score"})
    amap = ops.clamp(blue, 0.0, 1.0)
    amap.output(0).get_tensor().set_names({"anomaly_map"})
    (d / "patchcore").mkdir(parents=True)
    ov.save_model(ov.Model([score, amap], [x], "pc"), d / "patchcore/model.xml")
    (d / "patchcore/metadata.json").write_text(json.dumps({"threshold": 0.96, "brick_threshold": 0.75}))


class TestBrickScore(unittest.TestCase):
    def test_mask_covers_brick_and_mark_not_gripper(self):
        m = vinsp.brick_mask(scene(dot=True))
        self.assertIsNotNone(m)
        self.assertTrue(m[30, 30])        # the mark is inside the hull
        self.assertTrue(m[20, 20])
        self.assertFalse(m[:, 54:].any())  # gripper
        self.assertFalse(m[2, 2])          # wall

    def test_no_brick(self):
        self.assertIsNone(vinsp.brick_mask(np.full((64, 64, 3), 128, np.uint8)))

    def test_score_ignores_hot_gripper(self):
        img = scene(dot=False)
        amap = img[..., 2].astype(np.float32) / 255   # hot on the gripper only
        self.assertLess(vinsp.brick_score(amap, vinsp.brick_mask(img)), 0.6)
        img = scene(dot=True)
        amap = img[..., 2].astype(np.float32) / 255
        self.assertGreater(vinsp.brick_score(amap, vinsp.brick_mask(img)), 0.9)

    def test_brick_mode_end_to_end(self):
        size = 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in_clamped(tmp, size)
            cfg = {"crop": {"size": size},
                   "models": {"patchcore": str(tmp / "patchcore"), "classifier": "", "device": "CPU"},
                   "decision": {"score": "brick", "threshold": 0.5, "uncertain_band": 0.0, **DC}}
            ins = vinsp.Inspector(cfg)
            self.assertEqual(ins.brick_threshold, 0.75)   # metadata.json wins
            clean, _ = ins.run([scene(dot=False)])
            self.assertEqual((clean.kind, clean.outcome), ("brick", "good"))
            self.assertGreater(clean.image_score, 1.0)    # unclamped: the whole-crop score would have said bad
            marked, _ = ins.run([scene(dot=True)])
            self.assertEqual((marked.kind, marked.outcome), ("brick", "bad"))
            empty, _ = ins.run([np.full((size, size, 3), 128, np.uint8)])
            self.assertEqual(empty.kind, "image")         # no brick: falls back to the whole-crop score


if __name__ == "__main__":
    unittest.main()
