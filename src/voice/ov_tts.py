"""Kokoro-82M text to speech, run on Intel OpenVINO (CPU, GPU = iGPU). Offline once the model files are on disk.

    from voice.ov_tts import OVKokoro
    tts = OVKokoro(device="GPU")
    audio, sr = tts.say("Defect detected.", voice="bm_george")   # float32 mono, 24 kHz

kokoro-onnx does the text -> phonemes -> tokens part (espeak-ng bundled in pip); OpenVINO runs the ONNX graph.
On a 4-core cloud CPU OpenVINO was ~5x faster than onnxruntime (0.68 s vs 3.25 s for a 3 s sentence).
Model files (~120 MB, int8) live in models/voice/ (gitignored); fetch them once with `python src/voice/ov_tts.py --fetch`.
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "voice"
MODEL = MODEL_DIR / "kokoro-v1.0.int8.onnx"
VOICES = MODEL_DIR / "voices-v1.0.bin"
URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
VOICE = "bm_george"   # calm British "factory supervisor"; try bm_fable, bm_lewis, am_michael, bf_emma


def fetch() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in (MODEL, VOICES):
        if not f.exists():
            print(f"downloading {f.name} ...", flush=True)
            urllib.request.urlretrieve(URL + f.name, f)
    print(f"model files in {MODEL_DIR}")


class _OVSession:
    """Looks like the onnxruntime session kokoro-onnx calls (.run), but runs on OpenVINO."""

    def __init__(self, path: Path, device: str):
        import openvino as ov
        core = ov.Core()
        cache = MODEL_DIR / "ov_cache"
        cache.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(cache)})
        self.device = device
        # f32 matters: in bf16/f16 (CPU AMX / iGPU defaults) the vocoder's sine source loses its pitch
        # harmonics and the voice comes out hoarse. Checked on spectrograms against onnxruntime.
        self.model = core.compile_model(core.read_model(str(path)), device, {"INFERENCE_PRECISION_HINT": "f32"})
        self.last_ms = 0.0

    def run(self, _names, inputs: dict):
        t = time.perf_counter()
        res = self.model(inputs)
        self.last_ms = (time.perf_counter() - t) * 1000
        return [res[o] for o in self.model.outputs]


class OVKokoro:
    def __init__(self, device: str = "GPU", model: Path = MODEL, voices: Path = VOICES):
        from kokoro_onnx import Kokoro
        if not model.exists():
            raise FileNotFoundError(f"{model} missing: run python src/voice/ov_tts.py --fetch")
        self.k = Kokoro(str(model), str(voices))          # tokenizer, voices, chunking
        try:
            self.k.sess = _OVSession(model, device)        # swap the inference for OpenVINO
        except Exception as e:  # noqa: BLE001  (no iGPU driver etc.)
            print(f"(OpenVINO {device} failed: {e}; using CPU)", flush=True)
            self.k.sess = _OVSession(model, "CPU")
        self.device = self.k.sess.device

    def say(self, text: str, voice: str = VOICE, speed: float = 1.0, lang: str = "en-gb") -> tuple[np.ndarray, int]:
        return self.k.create(text, voice=voice, speed=speed, lang=lang)

    @property
    def last_ms(self) -> float:
        return self.k.sess.last_ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download the model files to models/voice/")
    ap.add_argument("--device", default="GPU", help="OpenVINO device: CPU or GPU (iGPU)")
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--text", default="Defect detected. Blue plate.")
    ap.add_argument("--out", type=Path, default=Path("/tmp/voice_test.wav"))
    a = ap.parse_args()
    if a.fetch:
        fetch()
        return
    import soundfile as sf
    tts = OVKokoro(a.device)
    for i in range(3):
        t = time.perf_counter()
        audio, sr = tts.say(a.text, a.voice)
        dt = time.perf_counter() - t
        print(f"run {i}: {dt * 1000:.0f} ms for {len(audio) / sr:.2f} s of speech on {tts.device} "
              f"(real-time factor {dt / (len(audio) / sr):.2f})")
    sf.write(a.out, audio, sr)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
