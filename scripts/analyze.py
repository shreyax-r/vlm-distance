"""Step 4. Reproduce the main results table, hypothesis decisions and breakdowns from the raw outputs.
CPU only, deterministic (fixed bootstrap seed). This is the command the paper's table comes from:

  python scripts/analyze.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmdist.analysis import analyse

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--cache", default="cache")
ap.add_argument("--outputs", default="outputs")
ap.add_argument("--out", default="results")
ap.add_argument("--backbones", nargs="+", default=["qwen", "smol"])
ap.add_argument("--n_boot", type=int, default=10_000)
a = ap.parse_args()

rep = analyse(a.data, a.cache, a.outputs, a.out, tuple(a.backbones), a.n_boot)
print(open(os.path.join(a.out, "main_table.md")).read())
print(f"frames {rep['n_frames']}, scenes {rep['n_scenes']}, objects {rep['n_gt']}")
print("validity:", rep["validity"]["passed"], "| serialiser floor on sensor depth:", {k: round(v, 4) for k, v in rep["floor"].items()})
for bb in a.backbones:
    for name, h in rep.get(bb, {}).get("hypotheses", {}).items():
        print(f"{bb} {name}: {'HOLDS' if h['passed'] else 'DOES NOT HOLD'}")
