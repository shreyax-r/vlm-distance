"""Step 5 (exploratory, no VLM). Caches detector and depth results under several post-filters so the
template baselines can be scored on all test frames and the detector settings compared on validation frames.

  python scripts/05_extras_perceive.py --split val               # 300 held-out train frames (setting selection)
  python scripts/05_extras_perceive.py --split test              # all 5,050 test frames (about 1 h on a T4)

Settings: detector threshold in {0.3, 0.4, 0.5, 0.6} (0.3 is the main study's setting; only raising is possible
because the detector runs once at 0.3) x class-wise duplicate removal in {off, IoU 0.5}.
Writes cache/extras_<split>.jsonl, one line per frame with the serialiser lines per setting. Resumable.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from vlmdist.geometry import serialise_boxes
from vlmdist.perception import Perception
from vlmdist.selection import load_split
from vlmdist.sunrgbd import read_depth

THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
NMS = [0.0, 0.5]          # 0.0 = off


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms(boxes, thr):
    """Class-wise greedy duplicate removal; boxes are (cls, x0, y0, x1, y1, score)."""
    keep = []
    for b in sorted(boxes, key=lambda b: -b[5]):
        if all(k[0] != b[0] or iou(k[1:5], b[1:5]) < thr for k in keep):
            keep.append(b)
    return keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    frames = load_split(a.data, a.split, a.n)
    path = os.path.join(a.cache, f"extras_{a.split}.jsonl")
    done = {json.loads(l)["frame"] for l in open(path)} if os.path.exists(path) else set()
    P = Perception()
    with open(path, "a") as out:
        for i, fr in enumerate(frames):
            if fr["frame"] in done:
                continue
            img = Image.open(fr["rgb"]).convert("RGB")
            K, Rt = np.array(fr["K"]), np.array(fr["Rtilt"])
            raw = P.detect(img, thr=0.3, return_scores=True)
            dp, ds = P.depth(img), read_depth(fr["depth"])
            cfg = {}
            for t in THRESHOLDS:
                for n in NMS:
                    b = [x for x in raw if x[5] >= t]
                    if n:
                        b = nms(b, n)
                    b = [x[:5] for x in b]
                    cfg[f"t{t}_n{n}"] = dict(n_boxes=len(b), lines_pred=serialise_boxes(dp, b, K, Rt),
                                             lines_sensor=serialise_boxes(ds, b, K, Rt),
                                             boxes=[list(x) for x in b])
            out.write(json.dumps(dict(frame=fr["frame"], cfg=cfg)) + "\n")
            out.flush()
            if i % 200 == 0:
                print(f"{i}/{len(frames)}", flush=True)
