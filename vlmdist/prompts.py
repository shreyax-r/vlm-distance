"""The prompts for conditions C0 to C3 and C5. Frozen on the validation split before any test frame is
scored; do not edit them after that. No heavy imports, so the supplementary builder can read them."""
from .geometry import CLASSES

BASE = ("List the obstacles ahead of the person as JSON of the form "
        '{"obstacles": [{"obj": <name>, "d": <distance in metres>, "o": <clock direction 1-12, 12 = straight ahead>}]}. '
        "Use only these class names: " + ", ".join(CLASSES) + ". Answer with JSON only.")

PROMPTS = {
    "C0": BASE,
    "C1": BASE + "\nThese objects were detected in the frame (class, clock direction):\n{S}\n"
                 "List these objects and estimate each distance in metres from the image.",
    "C2": BASE + "\nThese objects were detected in the frame with their measured distances (class, distance, clock direction):\n{S}\n"
                 "List these objects.",
}
PROMPTS["C3"] = PROMPTS["C2"]   # same prompt, adapters trained
PROMPTS["C5"] = PROMPTS["C2"]   # same prompt, S built from sensor depth


def build_prompt(cond, S_text=""):
    return PROMPTS[cond].replace("{S}", S_text)
