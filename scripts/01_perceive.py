"""Step 1. Frozen perception, cached once: detector boxes and the serialiser's lines S from predicted
depth (C1 to C4) and from sensor depth (C5, and the AbsRel floor). Resumable.

  python scripts/01_perceive.py --split test            # about 0.6 s per frame on a T4
  python scripts/01_perceive.py --split train           # needed for LoRA targets and the P baseline
  python scripts/01_perceive.py --split test --smoke    # 5 frames, prints what it produced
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
from vlmdist.sunrgbd import read_depth
from vlmdist.selection import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--data", default="data")
ap.add_argument("--cache", default="cache")
ap.add_argument("--n", type=int, default=0, help="subset of frames (by whole scenes, fixed seed); 0 = all")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
os.makedirs(a.cache, exist_ok=True)

frames = load_split(a.data, a.split, a.n, a.smoke)
path = os.path.join(a.cache, f"{a.split}_perception.jsonl") if not a.smoke else os.path.join(a.cache, f"{a.split}_perception_smoke.jsonl")
done = {json.loads(l)["frame"] for l in open(path)} if os.path.exists(path) else set()
P = Perception()

with open(path, "a") as out:
    for i, fr in enumerate(frames):
        if fr["frame"] in done:
            continue
        img = Image.open(fr["rgb"]).convert("RGB")
        K, Rt = np.array(fr["K"]), np.array(fr["Rtilt"])
        boxes = P.detect(img)
        dep_pred = P.depth(img)
        dep_sensor = read_depth(fr["depth"])
        rec = dict(frame=fr["frame"], boxes=boxes,
                   lines_pred=serialise_boxes(dep_pred, boxes, K, Rt),
                   lines_sensor=serialise_boxes(dep_sensor, boxes, K, Rt))
        out.write(json.dumps(rec) + "\n")
        out.flush()
        if a.smoke:
            print(fr["frame"], "boxes:", len(boxes), "S(pred):", [(l["cls"], round(l["d"], 1), l["hour"]) for l in rec["lines_pred"]],
                  "S(sensor):", [(l["cls"], round(l["d"], 1)) for l in rec["lines_sensor"]], "GT:", [(g[0], round(g[1], 1)) for g in fr["gts"]])
        elif i % 200 == 0:
            print(f"{i}/{len(frames)}", flush=True)
