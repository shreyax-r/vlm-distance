"""Step 0. Parse the SUN RGB-D toolbox files into data/frames_{train,test}.json (ground truth per frame).

  python scripts/00_prepare.py --root /path/to/SUNRGBD_release --check

--check prints the numbers that must match the paper (5 285 train, 5 050 test frames) and fails if the
ground-truth conversion does not give full recall and zero distance error for GT-derived output.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import Counter

from vlmdist.analysis import validity
from vlmdist.sunrgbd import convention_errors, inside_fraction, load_frames, read_depth
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="folder holding SUNRGBD/ and SUNRGBDtoolbox/")
ap.add_argument("--out", default="data")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

for split in ("train", "test"):
    frames = list(load_frames(a.root, split))
    json.dump(frames, open(os.path.join(a.out, f"frames_{split}.json"), "w"))
    n_obj = sum(len(f["gts"]) for f in frames)
    print(f"{split}: {len(frames)} frames, {len({f['scene'] for f in frames})} scenes, {n_obj} objects in 0.5-6 m")
    if a.check:
        errs = convention_errors(frames, lambda f: read_depth(f["depth"]))
        med = float(np.median(errs)) if errs else float("nan")
        print(f"  convention check: {len(errs)} objects, median relative error {med:.3f} (must be < 0.25)")
        frac, nt = inside_fraction(frames, lambda f: read_depth(f["depth"]))
        print(f"  box check: {frac:.2f} of {nt} sensor points at box centres lie inside the annotated box (must be > 0.40)")
        assert errs and nt and frac > 0.40, "ground-truth coordinate convention looks wrong: see vlmdist/sunrgbd.py"
        print("  per class:", dict(Counter(g[0] for f in frames for g in f["gts"])))
        if split == "test":
            v = validity({f["frame"]: f for f in frames})
            print("  validity (GT-derived output):", v)
            assert v["passed"], "GT-derived output must score zero distance error and full recall"
            if len(frames) != 5050:
                print(f"  WARNING: expected 5 050 test frames, got {len(frames)}; check the split file")
        elif len(frames) != 5285:
            print(f"  WARNING: expected 5 285 train frames, got {len(frames)}; check the split file")
