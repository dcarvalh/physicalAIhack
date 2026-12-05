"""What the robot says. One key per moment; several variants per key so it doesn't sound like a loop.

Clips are pre-rendered to src/voice/clips/<voice>/<key>__<i>.wav by render_clips.py (Kokoro TTS run on OpenVINO).
Keys starting with "num_" are the numbers used in "Brick <n>.".
"""
from __future__ import annotations

PHRASES: dict[str, list[str]] = {
    # sort loop states
    "online":      ["Sorting station online. Let's sort some bricks.",
                    "Quality control is open for business."],
    "brick":       ["Brick."],                               # followed by num_<n>
    "picking":     ["Picking.", "Going in.", "Picking it up."],
    "hand_pick":   ["Hand me a brick."],
    "lifting":     ["Lifting for inspection."],
    "inspecting":  ["Inspecting.", "Let's have a look.", "Inspecting all sides."],
    "good":        ["Good brick. Green plate.", "Looks perfect. Green plate.", "Clean. Green plate."],
    "bad":         ["Defect detected. Blue plate.", "Nice try. Defect detected.", "Rejected. Blue plate.",
                    "That one's faulty. Blue plate."],
    "uncertain":   ["Hmm. Not sure about this one. Playing it safe.",
                    "Borderline. I'll treat it as a defect."],
    "placing":     ["Placing."],
    "retry":       ["Hey, I was holding that. Retrying.", "Missed it. Trying again.", "Grip empty. Retrying."],
    "dropped":     ["I think I dropped it. Going back.", "Butterfingers. Trying again."],
    "give_up":     ["I give up on this one. Next brick."],
    "done":        ["All bricks sorted. Your move, judges.", "Batch complete."],
    "stop":        ["Stopping. Holding position."],
    "error":       ["Something went wrong. Holding position."],
    "sorted":      ["Sorted."],
    # demo / pitch extras
    "hello":       ["Hello. I'm the sorting arm. I check every brick with PatchCore on the Intel NPU, "
                    "and drive the arm with SmolVLA on the Intel GPU."],
    "intel":       ["Running fully offline on Intel Core Ultra. CPU, GPU and NPU."],
    "muted":       ["Voice off."],
    "unmuted":     ["Voice on."],
}

NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
           "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
for _i, _w in enumerate(NUMBERS):
    PHRASES[f"num_{_i}"] = [_w.capitalize() + "."]
