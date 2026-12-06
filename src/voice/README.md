# Voice: the arm says what it's doing

A calm "factory supervisor" voice plus earcons, driven by the sort loop's dashboard events. Owner: Peter.

```bash
./sort --real --voice                                     # starts the narrator next to the sort loop
python3 src/voice/narrator.py                             # or by hand, in a second terminal
python3 src/voice/narrator.py --demo                      # hear it without the robot
python3 src/voice/narrator.py --say hello                 # pitch intro line (keys: src/voice/phrases.py)
touch runs/voice/MUTE   # mute while running; rm to unmute (or start with --mute)
```

What it says (src/voice/phrases.py, several variants each, never the same one twice in a row):

| Event (events.jsonl / decisions.jsonl) | Sound |
|---|---|
| HOME "sort_cycle started" | boot jingle + "Sorting station online. Let's sort some bricks." |
| PRESENT brick n | "Brick n. Picking." (`--hand-pick`: "Hand me a brick.") |
| PRESENT again, same brick, no INSPECT | "Hey, I was holding that. Retrying." |
| PRESENT again after INSPECT (drop check) | "Butterfingers. Trying again." |
| INSPECT + one tick per PatchCore view | "Let's have a look." tick tick tick |
| UNROTATE, worst view good | chime + "Good brick. Green plate." |
| UNROTATE, worst view bad | low buzz + "Nice try. Defect detected." / "Rejected. Blue plate." |
| log "pick failed" | "I give up on this one. Next brick." |
| DONE / STOP | "All bricks sorted. Your move, judges." / "Stopping. Holding position." |

Rules: separate process that only reads files, so speech can never stall the arm. One line at a time, at most 2
waiting, lower-priority lines dropped first (verdicts win), stale lines skipped, same line not repeated within 4 s.

## Intel part: the voice is a neural TTS on OpenVINO

Clips are Kokoro-82M (int8 ONNX) run by **OpenVINO**, pre-rendered so playback costs nothing at run time.
`--live` also synthesises numbers on the fly (anomaly score vs threshold, cycle time) on the iGPU.

```bash
pip install kokoro-onnx soundfile        # only to render or for --live; playback needs neither
python3 src/voice/ov_tts.py --fetch      # ~120 MB to models/voice/ (gitignored)
PYTHONPATH=src python3 src/voice/ov_tts.py --device GPU     # benchmark: ms per sentence, real-time factor
PYTHONPATH=src python3 src/voice/render_clips.py --device GPU   # re-render clips (another voice: --voice bf_emma)
```

Cloud CPU (4 cores): OpenVINO 0.68 s vs onnxruntime 3.25 s for a 3 s sentence; all 57 clips in 28 s (RTF 0.31).
Gotcha: compile with `INFERENCE_PRECISION_HINT=f32`. In bf16/f16 (CPU AMX default, iGPU default) the vocoder's
sine source loses its pitch harmonics and the voice comes out hoarse (seen on spectrograms vs onnxruntime).
Laptop GPU/NPU numbers: not measured yet. NPU needs static shapes; not tried.

Audio player: paplay, pw-play, aplay, afplay or ffplay, whichever exists; without one it prints the lines.
