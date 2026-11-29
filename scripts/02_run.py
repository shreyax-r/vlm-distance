"""Step 2. Run one VLM condition over the test frames. Greedy decoding, resumable.

  python scripts/02_run.py --backbone smol --cond C0
  python scripts/02_run.py --backbone qwen --cond C3 --adapter adapters/qwen    # LoRA condition
  python scripts/02_run.py --backbone qwen --cond C2 --smoke                    # 5 frames

Writes outputs/<backbone>_<cond>.jsonl with the raw text, per-frame latency and the lines S given.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image

from vlmdist.geometry import format_lines
from vlmdist.selection import load_split
from vlmdist.vlm import VLM, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["qwen", "smol"], required=True)
ap.add_argument("--cond", choices=["C0", "C1", "C2", "C3", "C5", "C2cal"], required=True)
ap.add_argument("--adapter", default=None)
ap.add_argument("--split", default="test")
ap.add_argument("--data", default="data")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="outputs")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--scale", type=float, default=None, help="C2cal only: multiply predicted distances by this factor (default: results/extras.json, fitted on validation frames)")
a = ap.parse_args()
if a.cond == "C3" and not a.adapter:
    sys.exit("C3 needs --adapter (train it with scripts/03_train_lora.py)")
os.makedirs(a.out, exist_ok=True)

frames = load_split(a.data, a.split, a.n, a.smoke)
perc = {}
if a.cond != "C0":
    pp = os.path.join(a.cache, f"{a.split}_perception.jsonl")
    if a.smoke and os.path.exists(pp.replace(".jsonl", "_smoke.jsonl")):
        pp = pp.replace(".jsonl", "_smoke.jsonl")
    perc = {json.loads(l)["frame"]: json.loads(l) for l in open(pp)}
    missing = [f["frame"] for f in frames if f["frame"] not in perc]
    if missing:
        sys.exit(f"{len(missing)} frames have no cached perception (run 01_perceive.py --split {a.split} with the same --n first)")
# validation-split runs (prompt freezing) get their own file name and are never read by analyze.py
path = os.path.join(a.out, f"{a.backbone}_{a.cond}{'' if a.split == 'test' else '_' + a.split}{'_smoke' if a.smoke else ''}.jsonl")
done = {json.loads(l)["frame"] for l in open(path)} if os.path.exists(path) else set()

vlm = VLM(a.backbone, adapter=a.adapter if a.cond == "C3" else None)
key = {"C1": "lines_pred", "C2": "lines_pred", "C2cal": "lines_pred", "C3": "lines_pred", "C5": "lines_sensor"}.get(a.cond)
scale = 1.0
if a.cond == "C2cal":    # exploratory: C2 with distances multiplied by one factor fitted on validation frames
    scale = a.scale if a.scale else json.load(open("results/extras.json"))["calibration"]["scale"]
    print("C2cal scale factor:", scale, flush=True)
with open(path, "a") as out:
    for i, fr in enumerate(frames):
        if fr["frame"] in done:
            continue
        lines = perc[fr["frame"]][key] if key else None
        if lines is not None and scale != 1.0:
            lines = [dict(l, d=l["d"] * scale) for l in lines]
        S = format_lines(lines, with_distance=a.cond != "C1") if lines is not None else ""
        text, dt = vlm.generate(Image.open(fr["rgb"]).convert("RGB"), build_prompt("C2" if a.cond == "C2cal" else a.cond, S or "(none)"))
        out.write(json.dumps(dict(frame=fr["frame"], text=text, latency_s=dt, S=lines)) + "\n")
        out.flush()
        if a.smoke:
            print(fr["frame"], "|", text[:200].replace("\n", " "), f"| {dt:.1f}s")
        elif i % 100 == 0:
            print(f"{i}/{len(frames)}", flush=True)
if torch.cuda.is_available():
    json.dump(dict(peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9),
              open(path.replace(".jsonl", ".memory.json"), "w"))
