"""Parse a VLM answer into obstacle entries. Unparsable output counts as empty (never raises)."""
import ast
import json
import re

from .geometry import CLASSES, bearing_from_clock_hour

SYNONYMS = {
    "bed": "bed", "beds": "bed",
    "table": "table", "tables": "table", "dining table": "table", "coffee table": "table",
    "sofa": "sofa", "couch": "sofa", "sofas": "sofa",
    "chair": "chair", "chairs": "chair", "armchair": "chair", "stool": "chair",
    "toilet": "toilet", "wc": "toilet",
    "desk": "desk", "desks": "desk",
    "dresser": "dresser", "chest of drawers": "dresser", "cabinet": "dresser",
    "night stand": "night stand", "nightstand": "night stand", "night_stand": "night stand",
    "bedside table": "night stand",
    "bookshelf": "bookshelf", "bookcase": "bookshelf", "shelf": "bookshelf", "bookshelves": "bookshelf",
    "bathtub": "bathtub", "bath tub": "bathtub", "bath": "bathtub", "tub": "bathtub",
}
assert set(SYNONYMS.values()) <= set(CLASSES)


def canonical_class(name):
    return SYNONYMS.get(str(name).strip().lower().replace("-", " "))


def _json_candidates(text):
    """Outermost {...} and [...] spans, the one that opens first in the text tried first, so that a list holding a
    single object, [{"obj": ...}], is read as a list and not as that one inner object."""
    text = re.sub(r"```(?:json)?", " ", text)
    spans = []
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            spans.append((i, text[i:j + 1]))
    for _, span in sorted(spans):
        yield span


def _loads(text):
    """json.loads, falling back to a Python literal: SmolVLM often answers {'obj': 'table', 'd': 1.5} with single quotes."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        v = ast.literal_eval(text)       # literals only, never executes code
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        raise json.JSONDecodeError("not JSON or a Python literal", text, 0)
    if not isinstance(v, (dict, list)):
        raise json.JSONDecodeError("not a dict or list", text, 0)
    return v


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _number(v, metres=False):
    """Number from a JSON value or a string such as '1.8 m', 'about 2 metres', "12 o'clock".
    With metres=True a trailing cm / ft unit is converted to metres. Raises ValueError if there is none."""
    if isinstance(v, bool):
        raise ValueError("bool")
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUM.search(str(v))
    if not m:
        raise ValueError("no number")
    x = float(m.group())
    if metres:
        u = str(v)[m.end():].lower()
        if re.match(r"\s*(cm|centimet)", u):
            x /= 100.0
        elif re.match(r"\s*(ft|feet|foot)", u):
            x *= 0.3048
    return x


def parse_answer(text):
    """Returns (entries, ok). entries: list of dict(cls, d, theta). ok False if no JSON could be read."""
    obj = None
    for cand in _json_candidates(text or ""):
        try:
            obj = _loads(cand)
            break
        except json.JSONDecodeError:
            continue
    if obj is None:
        # truncated answer (generation limit hit mid-list): keep the complete objects, drop the broken tail
        items = []
        for m in re.finditer(r"\{[^{}]*\}", re.sub(r"```(?:json)?", " ", text or "")):
            try:
                it = _loads(m.group())
            except json.JSONDecodeError:
                continue
            if isinstance(it, dict) and ("obj" in it or "object" in it):
                items.append(it)
        if not items:
            return [], False
        obj = items
    if isinstance(obj, dict) and "obstacles" not in obj and ("obj" in obj or "object" in obj):
        obj = [obj]                      # a bare single object
    items = obj.get("obstacles", []) if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return [], False
    entries = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cls = canonical_class(it.get("obj", it.get("object", "")))
        try:
            d = _number(it["d"] if "d" in it else it["distance"], metres=True)
            theta = bearing_from_clock_hour(round(_number(it["o"] if "o" in it else it["clock"])))
        except (KeyError, TypeError, ValueError):
            continue
        if cls is None or not d > 0:
            continue
        entries.append(dict(cls=cls, d=d, theta=theta))
    return entries, True
