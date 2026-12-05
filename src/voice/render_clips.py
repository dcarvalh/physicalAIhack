"""Pre-render every phrase in phrases.py (Kokoro TTS on OpenVINO) plus the earcons, so the narrator only plays WAVs.

    python src/voice/ov_tts.py --fetch                         # once, ~120 MB to models/voice/
    PYTHONPATH=src python src/voice/render_clips.py            # -> src/voice/clips/bm_george/*.wav (+ earcons)
    PYTHONPATH=src python src/voice/render_clips.py --voice bf_emma --device GPU

Prints the OpenVINO time per clip and a summary (for the Intel slide).
"""
from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 24000


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def trim(audio: np.ndarray, sr: int = SR, thr: float = 0.01, pad_s: float = 0.04) -> np.ndarray:
    idx = np.flatnonzero(np.abs(audio) > thr)
    if idx.size == 0:
        return audio
    pad = int(pad_s * sr)
    a = audio[max(0, idx[0] - pad): idx[-1] + pad]
    return a / max(1e-6, np.abs(a).max()) * 0.9


def _tone(freqs, dur, sr=SR, decay=6.0, vol=0.5):
    t = np.arange(int(dur * sr)) / sr
    env = np.exp(-decay * t) * np.minimum(1, t / 0.005)
    return vol * env * sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)


def earcons() -> dict[str, np.ndarray]:
    gap = np.zeros(int(0.06 * SR))
    good = np.concatenate([_tone([880, 1760], 0.18), gap, _tone([1318.5, 2637], 0.45)])        # rising two-note chime
    t = np.arange(int(0.45 * SR)) / SR
    buzz = 0.35 * np.sign(np.sin(2 * np.pi * 110 * t)) * np.exp(-2.5 * t) * np.minimum(1, t / 0.01)
    bad = np.convolve(buzz, np.ones(24) / 24, mode="same")                                       # low soft buzz
    tick = _tone([2000], 0.05, decay=80, vol=0.35)                                               # inspection shutter
    boot = np.concatenate([_tone([523.25], 0.12), _tone([659.25], 0.12), _tone([783.99, 1046.5], 0.4)])
    return {"ear_good": good, "ear_bad": bad, "ear_tick": tick, "ear_boot": boot}


def main() -> None:
    from voice.ov_tts import VOICE, OVKokoro
    from voice.phrases import PHRASES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--device", default="GPU", help="OpenVINO device (GPU = iGPU, falls back to CPU)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--only", nargs="*", help="render only these keys")
    a = ap.parse_args()

    out = HERE / "clips" / a.voice
    out.mkdir(parents=True, exist_ok=True)
    for k, v in earcons().items():
        write_wav(HERE / "clips" / f"{k}.wav", v)
    tts = OVKokoro(a.device)
    times, n_s = [], 0.0
    for key, variants in PHRASES.items():
        if a.only and key not in a.only:
            continue
        for i, text in enumerate(variants):
            t = time.perf_counter()
            audio, sr = tts.say(text, a.voice, a.speed)
            times.append(time.perf_counter() - t)
            audio = trim(np.asarray(audio, dtype=np.float32), sr)
            n_s += len(audio) / sr
            write_wav(out / f"{key}__{i}.wav", audio, sr)
            print(f"{key}__{i}: {times[-1] * 1000:5.0f} ms  {text}", flush=True)
    meta = {"voice": a.voice, "device": tts.device, "clips": len(times), "speech_s": round(n_s, 1),
            "synth_s": round(sum(times), 2), "rtf": round(sum(times) / max(n_s, 1e-6), 3),
            "rendered": time.strftime("%Y-%m-%d %H:%M")}
    (out / "render.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
