"""Step 4. End-to-end latency per condition, measured alone on the GPU (run after the main runs finish).

  python scripts/04_latency.py --n 100        # writes results/latency.json

Per frame: detector (C1, C2), depth model (C2 only), serialiser, and VLM generation, all synchronised.
The first 3 frames are warm-up. Added latency of depth text = mean(C2 total) - mean(C1 total).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image

from vlmdist.geometry import format_lines, serialise_boxes
from vlmdist.perception import Perception
from vlmdist.selection import load_split
from vlmdist.vlm import VLM, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
frames = load_split(a.data, "test", a.n)
P = Perception()


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t


res = {}
for bb in ("smol", "qwen"):
    V = VLM(bb)
    res[bb] = {}
    for cond in ("C0", "C1", "C2"):
        rows = []
        for i, fr in enumerate(frames):
            img = Image.open(fr["rgb"]).convert("RGB")
            K, Rt = np.array(fr["K"]), np.array(fr["Rtilt"])
            td = tdep = ts = 0.0
            S = ""
            if cond != "C0":
                boxes, td = timed(lambda: P.detect(img))
                if cond == "C2":
                    depth, tdep = timed(lambda: P.depth(img))
                else:   # conservative: C1's depth is not timed, so the depth network counts as added cost of C2
                    from vlmdist.sunrgbd import read_depth
                    depth = read_depth(fr["depth"])
                lines, ts = timed(lambda: serialise_boxes(depth, boxes, K, Rt))
                S = format_lines(lines, with_distance=cond != "C1")
            (_, tv) = timed(lambda: V.generate(img, build_prompt(cond, S or "(none)")))
            rows.append((td, tdep, ts, tv))
        rows = np.array(rows[3:])      # drop warm-up
        m = rows.mean(0)
        res[bb][cond] = dict(detector_s=m[0], depth_s=m[1], serialiser_s=m[2], vlm_s=m[3], total_s=float(m.sum()), n=len(rows))
        print(bb, cond, {k: round(v, 3) for k, v in res[bb][cond].items()}, flush=True)
    del V
    torch.cuda.empty_cache()
json.dump(res, open(os.path.join(a.out, "latency.json"), "w"), indent=1)
print("wrote", os.path.join(a.out, "latency.json"))
