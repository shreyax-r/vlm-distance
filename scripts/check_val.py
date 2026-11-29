"""Prompt freezing helper: scores the validation-split outputs (never test) and shows examples.
  python scripts/check_val.py            # table for every outputs/*_val.jsonl
  python scripts/check_val.py --show smol_C2 3
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from vlmdist.analysis import score, vlm_preds
from vlmdist.metrics import summarise
from vlmdist.parse import parse_answer
from vlmdist.selection import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--outputs", default="outputs")
ap.add_argument("--show", nargs=2, default=None, metavar=("RUN", "N"))
a = ap.parse_args()
frames = {f["frame"]: f for f in load_split(a.data, "val", 0)}
cache = {json.loads(l)["frame"]: json.loads(l) for l in open("cache/val_perception.jsonl")}
print(f"{'run':12} {'n':>4} {'unparsed':>8} {'ans/frame':>9} {'lines/frame':>11} {'AbsRel':>7} {'cover':>6} {'prec':>6} {'halluc':>6} {'copy%':>6}")
for path in sorted(glob.glob(os.path.join(a.outputs, "*_val.jsonl"))):
    name = os.path.basename(path)[:-len("_val.jsonl")]
    recs = [json.loads(l) for l in open(path)]
    ids = [r["frame"] for r in recs]
    fn, f = vlm_preds(recs)
    m = summarise(score(frames, ids, fn))
    n_ans = np.mean([len(parse_answer(r["text"])[0]) for r in recs])
    n_s = np.mean([len(r["S"]) for r in recs if r.get("S") is not None] or [float("nan")])
    # share of stated distances that equal a supplied distance to 0.1 m (copying)
    cp = []
    for r in recs:
        if r.get("S"):
            sup = {round(s["d"], 1) for s in r["S"]}
            cp += [round(e["d"], 1) in sup for e in parse_answer(r["text"])[0]]
    print(f"{name:12} {len(recs):4d} {f[0]:8d} {n_ans:9.1f} {n_s:11.1f} {m['AbsRel']:7.3f} {m['coverage']:6.2f} {m['precision']:6.2f} {m['halluc']:6.2f} {100*np.mean(cp) if cp else float('nan'):6.0f}")
if a.show:
    run, n = a.show[0], int(a.show[1])
    for r in [json.loads(l) for l in open(os.path.join(a.outputs, run + "_val.jsonl"))][:n]:
        print("\n---", r["frame"], "\nS:", r.get("S"), "\nGT:", frames[r["frame"]]["gts"], "\nANSWER:", r["text"][:600])
