"""Collects what the supplementary PDF needs from the server: GPU, package versions, LoRA training logs, peak memory,
and the qualitative examples. Read-only. Run from the repository folder with the venv active:

  python scripts/collect_info.py

Example frames are chosen by a rule fixed here, not by looking at results: the first frame (sorted id) of each of the first three
scenes of a seed-0 permutation of the evaluated scenes, plus one failure case: the evaluated frame with the highest mean relative
distance error of Qwen2.5-VL-3B C2 among frames with at least two matched objects.
"""
import glob
import importlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from vlmdist.analysis import load_jsonl, score, vlm_preds
from vlmdist.parse import parse_answer

out = {}
try:
    out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
except Exception as e:
    out["gpu"] = f"unavailable: {e}"
out["python"] = sys.version.split()[0]
out["packages"] = {}
for m in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "numpy", "scipy", "PIL", "matplotlib"):
    try:
        out["packages"][m] = getattr(importlib.import_module(m), "__version__", "?")
    except Exception:
        out["packages"][m] = "not installed"
out["training_log"] = {os.path.basename(os.path.dirname(p)): json.load(open(p)) for p in glob.glob("adapters/*/training_log.json")}
out["epoch_lines"] = {}
for p in glob.glob("logs/*_lora.log"):
    out["epoch_lines"][os.path.basename(p)] = [l.strip() for l in open(p) if re.match(r"\s*epoch \d+: train loss", l) or "early stopping" in l]
out["memory"] = {os.path.basename(p): json.load(open(p)) for p in glob.glob("outputs/*.memory.json")}

frames = {f["frame"]: f for f in json.load(open("data/frames_test.json"))}
runs = {(b, c): load_jsonl(f"outputs/{b}_{c}.jsonl") for b in ("qwen", "smol") for c in ("C0", "C1", "C2", "C3", "C5")
        if os.path.exists(f"outputs/{b}_{c}.jsonl")}
ids = sorted(set.intersection(*[{r["frame"] for r in v} for v in runs.values()]) & set(frames))
scenes = sorted({frames[i]["scene"] for i in ids})
order = np.random.default_rng(0).permutation(len(scenes))
chosen = [min(i for i in ids if frames[i]["scene"] == scenes[k]) for k in order[:3]]
fn, _ = vlm_preds(runs[("qwen", "C2")])
res = score(frames, ids, fn)
errs = {}
for r in res:
    rel = [abs(r.matches[g.gid][0] - g.d) / g.d for g in r.gts if g.gid in r.matches]
    if len(rel) >= 2:
        errs[r.frame] = float(np.mean(rel))
fail = max(errs, key=errs.get) if errs else None


def example(fid, kind):
    e = dict(frame=fid, kind=kind, scene=frames[fid]["scene"], gt=[(c, round(d, 2), round(t, 1)) for c, d, t in frames[fid]["gts"]], runs={})
    for (b, c), recs in runs.items():
        by = {r["frame"]: r for r in recs}
        if fid in by:
            r = by[fid]
            e["runs"][f"{b}_{c}"] = dict(text=r["text"][:700], parsed=[(x["cls"], round(x["d"], 2), round(x["theta"])) for x in parse_answer(r["text"])[0]])
            if c in ("C1", "C2") and r.get("S") is not None:
                e["runs"][f"{b}_{c}"]["S"] = [(l["cls"], round(l["d"], 2), l["hour"]) for l in r["S"]]
    return e


out["examples"] = [example(f, "rule") for f in chosen] + ([dict(example(fail, "failure"), mean_rel_error=errs[fail])] if fail else [])
out["n_frames"] = len(ids)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/info.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1, default=float))
print("examples:", [e["frame"] for e in out["examples"]])
