"""Voice for the sort loop: it says what the arm is doing ("Brick 3. Picking.", "Defect detected. Blue plate.").

Runs as its own process next to sort_cycle.py and only *reads* the files the loop already writes, so it can never
slow down or stop the arm:
  runs/dashboard/events.jsonl   state / brick / log events (src/dashboard/emit.py, docs/interfaces.md)
  runs/inspect/decisions.jsonl  one PatchCore verdict per inspection view (vision.inspector)

    python3 src/voice/narrator.py                 # in a second terminal, before or after sort_master.py --real
    python3 src/voice/narrator.py --demo          # no robot: plays a scripted good / retry / defect / done run
    python3 src/voice/narrator.py --say hello     # one phrase (keys in phrases.py)
    python3 src/voice/narrator.py --live          # also speaks live numbers (scores, cycle time) via Kokoro on OpenVINO
    python3 src/voice/narrator.py --mute          # start muted
    touch runs/voice/MUTE  /  rm runs/voice/MUTE  # mute / unmute while it runs

Audio is pre-rendered WAVs in src/voice/clips/ (Kokoro-82M on OpenVINO, render_clips.py), played with
paplay / pw-play / aplay / afplay / ffplay, whichever exists. Earcons: chime = good, low buzz = defect, tick = photo.
No spam: one clip at a time, at most 2 waiting, stale lines are dropped, the same line is not repeated within 4 s.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
CLIPS = HERE / "clips"
EVENTS = Path(os.environ.get("DASHBOARD_DIR", ROOT / "runs" / "dashboard")) / "events.jsonl"
DECISIONS = ROOT / "runs" / "inspect" / "decisions.jsonl"
MUTE_FILE = ROOT / "runs" / "voice" / "MUTE"
VOICE = os.environ.get("VOICE", "bm_george")


def uncertain_route() -> str:
    try:
        import tomllib
        cfg = tomllib.loads((ROOT / "src" / "vision" / "vision.toml").read_text())
        return cfg["decision"].get("uncertain_route", "bad")
    except Exception:  # noqa: BLE001
        return "bad"


# ---------------------------------------------------------------- audio out
def _player() -> list[str] | None:
    for cmd in (["paplay"], ["pw-play"], ["aplay", "-q"], ["afplay"],
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def _join_wavs(paths: list[Path], gap_s: float = 0.08) -> Path:
    """Concatenate clips (same format) into one temp WAV so 'Brick' + 'seven.' plays without a hiccup."""
    frames, params = [], None
    for p in paths:
        with wave.open(str(p)) as w:
            if params is None:
                params = w.getparams()
            elif (w.getframerate(), w.getnchannels()) != (params.framerate, params.nchannels):
                continue
            frames.append(w.readframes(w.getnframes()))
            frames.append(b"\0" * int(gap_s * params.framerate) * params.sampwidth * params.nchannels)
    fd, out = tempfile.mkstemp(suffix=".wav", prefix="voice_")
    os.close(fd)
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(b"".join(frames))
    return Path(out)


class Speaker:
    """One worker thread plays utterances in order. say() never blocks."""

    def __init__(self, voice: str = VOICE, mute: bool = False, earcons: bool = True, live=None, dry: bool = False):
        self.dir = CLIPS / voice
        self.muted = mute
        self.earcons = earcons
        self.live = live            # OVKokoro or None
        self.dry = dry              # print only (tests / no sound card)
        self.cmd = _player()
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        self.last_said: dict[str, float] = {}
        self.last_variant: dict[str, int] = {}
        if not self.dir.exists():
            print(f"(voice: no clips in {self.dir}; run render_clips.py; falling back to espeak-ng / text)")
        if self.cmd is None and not dry:
            print("(voice: no audio player found (paplay/aplay/afplay/ffplay); printing lines instead)")
        threading.Thread(target=self._run, daemon=True).start()

    # -- what to say
    def clip(self, key: str) -> Path | None:
        if key.startswith("ear_"):
            p = CLIPS / f"{key}.wav"
            return p if p.exists() else None
        variants = sorted(self.dir.glob(f"{key}__*.wav"))
        if not variants:
            return None
        i = random.randrange(len(variants))
        if len(variants) > 1 and i == self.last_variant.get(key):
            i = (i + 1) % len(variants)
        self.last_variant[key] = i
        return variants[i]

    def say(self, *keys: str, text: str | None = None, ttl: float = 6.0, cooldown: float = 4.0,
            tag: str | None = None, prio: int = 0) -> bool:
        """Queue clips (played back to back), or free text if --live. tag = dedupe key (default: the keys)."""
        tag = tag or "+".join(keys) or (text or "")
        now = time.time()
        if MUTE_FILE.exists() != self.muted:   # runtime mute toggle
            self.muted = MUTE_FILE.exists()
            print(f"(voice {'muted' if self.muted else 'unmuted'})", flush=True)
        if self.muted or now - self.last_said.get(tag, 0) < cooldown:
            return False
        keys = tuple(k for k in keys if self.earcons or not k.startswith("ear_"))
        self.last_said[tag] = now
        with self.q.mutex:                     # keep up with the arm: at most 2 waiting, drop the least important
            waiting = self.q.queue
            while len(waiting) >= 2:
                drop = min(range(len(waiting)), key=lambda i: (waiting[i][0], i))   # lowest prio, then oldest
                if waiting[drop][0] > prio:
                    return False
                del waiting[drop]
        self.q.put((prio, now + ttl, keys, text))
        return True

    # -- playing
    def _run(self) -> None:
        while True:
            _prio, expires, keys, text = self.q.get()
            if time.time() > expires or self.muted:
                continue
            self.busy = True
            try:
                self._play(keys, text)
            except Exception as e:  # noqa: BLE001  never die on audio trouble
                print(f"(voice: {e})", flush=True)
            finally:
                self.busy = False

    def _play(self, keys: tuple[str, ...], text: str | None) -> None:
        paths, words, words_live = [], [], ""
        for k in keys:
            p = self.clip(k)
            if p:
                paths.append(p)
            elif not k.startswith("ear_"):
                from voice.phrases import PHRASES
                words.append(random.choice(PHRASES.get(k, [k])))
        if text and self.live is not None:
            try:
                import numpy as np
                from voice.render_clips import trim, write_wav
                audio, sr = self.live.say(text)
                fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="voice_live_")
                os.close(fd)
                write_wav(Path(tmp), trim(np.asarray(audio, dtype=np.float32), sr), sr)
                paths.append(Path(tmp))
                words_live = text
                print(f"(voice live: {self.live.last_ms:.0f} ms on OpenVINO {self.live.device})", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"(voice live failed: {e})", flush=True)
                words.append(text)
        elif text:
            words.append(text)
        label = " ".join([k for k in keys if k.startswith("ear_")] + [p.stem for p in paths if "__" in p.stem]
                         + words + [words_live])
        print(f"[voice] {label}", flush=True)
        if self.dry or self.cmd is None:
            time.sleep(0.05 * len(paths))
            return
        if paths:
            wav = _join_wavs(paths) if len(paths) > 1 else paths[0]
            subprocess.run([*self.cmd, str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for p in {wav, *paths}:
                if p.name.startswith("voice_"):
                    p.unlink(missing_ok=True)
        if words and self.espeak:
            subprocess.run([self.espeak, "-v", "en-gb", "-s", "165", " ".join(words)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- events -> speech
def brick_keys(n) -> list[str]:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return []
    return ["brick", f"num_{n}"] if 0 <= n <= 20 else []


class Narrator:
    def __init__(self, spk: Speaker, live_numbers: bool = False):
        self.spk = spk
        self.live_numbers = live_numbers
        self.brick = None             # current brick number
        self.seen_inspect = False     # INSPECT happened since the last PRESENT of this brick
        self.views: dict[str, list[dict]] = {}   # "b003" -> per-view decisions
        self.announced: set = set()   # bricks whose verdict was spoken
        self.route_uncertain = uncertain_route()
        self.hand_pick = False

    # -- the loop's events (events.jsonl)
    def on_event(self, ev: dict) -> None:
        typ = ev.get("type")
        if typ == "state":
            self.on_state(ev.get("state", ""), ev.get("brick"), ev.get("note", ""))
        elif typ == "brick":
            n = ev.get("brick")
            if n not in self.announced:
                self.verdict(n, ev.get("verdict"))
            if self.live_numbers and ev.get("cycle_s"):
                self.spk.say(text=f"Sorted in {ev['cycle_s']:.0f} seconds.", tag="cycle", ttl=8)
        elif typ == "log" and "pick failed" in ev.get("text", ""):
            self.spk.say("give_up", ttl=8, prio=1)

    def on_state(self, st: str, n, note: str) -> None:
        if st == "HOME" and "start" in note:
            self.spk.say("ear_boot", "online", ttl=10)
        elif st == "PRESENT":
            if n == self.brick:       # same brick again = the last try failed
                self.spk.say("dropped" if self.seen_inspect else "retry", ttl=8, cooldown=2, prio=1)
            else:
                self.brick = n
                self.spk.say(*brick_keys(n), "hand_pick" if self.hand_pick else "picking", tag=f"present{n}")
            self.seen_inspect = False
        elif st == "INSPECT":
            self.seen_inspect = True
            self.spk.say("inspecting", ttl=4, cooldown=8)
        elif st == "UNROTATE":
            self.verdict(n, None)
        elif st == "DONE":
            self.spk.say("done", ttl=15, prio=3)
        elif st == "STOP":
            self.spk.say("stop", ttl=10, prio=3)
        elif st == "ERROR":
            self.spk.say("error", ttl=10, prio=3)

    # -- PatchCore per-view decisions (decisions.jsonl): a tick per photo
    def on_decision(self, rec: dict) -> None:
        name = str(rec.get("brick", ""))       # sort_cycle names views b003v01
        if len(name) >= 5 and name[0] == "b" and "v" in name[1:]:
            self.views.setdefault(name.split("v")[0], []).append(rec)
            self.spk.say("ear_tick", ttl=1.5, cooldown=0.3, tag=f"tick{name}")

    def verdict(self, n, fallback: str | None) -> None:
        """Speak good / defect once per brick: from the inspection views, else from the brick event."""
        try:
            views = self.views.get(f"b{int(n):03d}", [])
        except (TypeError, ValueError):
            views = []
        rank = {"good": 0, "uncertain": 1, "bad": 2}
        worst = max(views, key=lambda r: (rank.get(r.get("outcome"), 0), r.get("score", 0)), default=None)
        outcome = worst.get("outcome") if worst else fallback
        if outcome is None:
            return                     # wait for the brick event
        self.announced.add(n)
        route = self.route_uncertain if outcome == "uncertain" else outcome
        ear = "ear_bad" if route == "bad" else "ear_good"
        line = {"good": "good", "bad": "bad", "uncertain": "uncertain"}.get(outcome, route)
        text = None
        if self.live_numbers and worst and worst.get("threshold"):
            ratio = worst["score"] / worst["threshold"]
            text = f"Anomaly score {ratio:.1f} times the threshold, worst of {len(views)} views."
        self.spk.say(ear, line, ttl=10, cooldown=0, tag=f"verdict{n}", prio=2)
        if text:
            self.spk.say(text=text, ttl=10, tag=f"score{n}", prio=1)


# ---------------------------------------------------------------- file tailing
class Tail:
    """Yields new JSON lines appended to a file; starts at the end (no replay of old runs); survives rotation."""

    def __init__(self, path: Path, from_start: bool = False):
        self.path, self.pos = path, 0
        if path.exists() and not from_start:
            self.pos = path.stat().st_size

    def lines(self):
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        if size < self.pos:            # truncated / new file
            self.pos = 0
        if size == self.pos:
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        end = data.rfind(b"\n") + 1     # only complete lines
        self.pos += end
        for line in data[:end].splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue


def demo(nar: Narrator) -> None:
    """Scripted run: good brick, an empty grip + retry, a defect, done."""
    script = [
        ({"type": "state", "state": "HOME", "note": "sort_cycle started"}, 4.0),
        ({"type": "state", "state": "PRESENT", "brick": 1}, 2.5),
        ({"type": "state", "state": "FREEZE", "brick": 1}, 0.5),
        ({"type": "state", "state": "INSPECT", "brick": 1}, 1.2),
        *[({"_decision": {"brick": f"b001v{k:02d}", "outcome": "good", "score": 0.3, "threshold": 0.5}}, 0.6)
          for k in range(4)],
        ({"type": "state", "state": "UNROTATE", "brick": 1}, 3.0),
        ({"type": "state", "state": "PLACE", "brick": 1}, 1.0),
        ({"type": "brick", "brick": 1, "verdict": "good", "plate": "green", "cycle_s": 21.4}, 2.0),
        ({"type": "state", "state": "PRESENT", "brick": 2}, 2.5),
        ({"type": "state", "state": "PRESENT", "brick": 2}, 3.0),           # empty grip
        ({"type": "state", "state": "INSPECT", "brick": 2}, 1.2),
        *[({"_decision": {"brick": f"b002v{k:02d}", "outcome": o, "score": s, "threshold": 0.5}}, 0.6)
          for k, (o, s) in enumerate([("good", 0.4), ("bad", 0.93), ("good", 0.45), ("good", 0.3)])],
        ({"type": "state", "state": "UNROTATE", "brick": 2}, 3.5),
        ({"type": "brick", "brick": 2, "verdict": "bad", "plate": "blue", "cycle_s": 24.9}, 2.0),
        ({"type": "state", "state": "DONE"}, 4.0),
    ]
    for ev, wait in script:
        if "_decision" in ev:
            nar.on_decision(ev["_decision"])
        else:
            nar.on_event(ev)
        time.sleep(wait)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default=VOICE, help="clip folder under src/voice/clips")
    ap.add_argument("--mute", action="store_true", help="start muted (rm runs/voice/MUTE to unmute)")
    ap.add_argument("--no-earcons", action="store_true", help="words only, no chime / buzz / tick")
    ap.add_argument("--live", action="store_true", help="also speak live numbers with Kokoro on OpenVINO")
    ap.add_argument("--device", default="GPU", help="OpenVINO device for --live (GPU = iGPU)")
    ap.add_argument("--hand-pick", action="store_true", help="say 'Hand me a brick' instead of 'Picking'")
    ap.add_argument("--demo", action="store_true", help="play a scripted run, no robot needed")
    ap.add_argument("--say", nargs="+", help="play these phrase keys and exit")
    ap.add_argument("--dry", action="store_true", help="print what would be said, no sound")
    ap.add_argument("--from-start", action="store_true", help="replay the event files from the beginning")
    a = ap.parse_args()

    MUTE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if a.mute:
        MUTE_FILE.touch()
    elif MUTE_FILE.exists():
        MUTE_FILE.unlink()
    live = None
    if a.live:
        from voice.ov_tts import OVKokoro
        live = OVKokoro(a.device)
        print(f"live TTS: Kokoro on OpenVINO {live.device}", flush=True)
    spk = Speaker(a.voice, mute=a.mute, earcons=not a.no_earcons, live=live, dry=a.dry)
    nar = Narrator(spk, live_numbers=a.live)
    nar.hand_pick = a.hand_pick

    def drain(seconds: float = 30) -> None:
        t = time.time()
        time.sleep(0.2)
        while (not spk.q.empty() or spk.busy) and time.time() - t < seconds:
            time.sleep(0.1)

    if a.say:
        spk.say(*a.say, ttl=30)
        drain()
        return
    if a.demo:
        demo(nar)
        drain()
        return

    print(f"voice: listening to {EVENTS} and {DECISIONS} (Ctrl+C to quit, touch {MUTE_FILE} to mute)", flush=True)
    ev_tail, dec_tail = Tail(EVENTS, a.from_start), Tail(DECISIONS, a.from_start)
    try:
        while True:
            for rec in dec_tail.lines():
                nar.on_decision(rec)
            for ev in ev_tail.lines():
                nar.on_event(ev)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("voice: bye")


if __name__ == "__main__":
    main()
