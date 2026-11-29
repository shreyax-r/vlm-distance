"""Step 7 (exploratory, CPU only). C2cal = C2 with every supplied distance multiplied by one factor fitted on
validation frames (results/extras.json). Compared with C1 and C2 on their own common set, per backbone.
Post hoc: the pre-registered H2 decision (scripts/analyze.py) is not changed by this.

  python scripts/07_c2cal_analyze.py          # needs outputs/<backbone>_{C1,C2,C2cal}.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vlmdist.analysis import (MARGIN, MIN_REL_REDUCTION, NICE, boot_all, copy_pairs, copy_stats,
                              load_jsonl, score, vlm_preds)
from vlmdist.metrics import (bootstrap_counts, ci, common_set, metrics_from_sums, paired_diff, scene_stats)

METRICS = ["AbsRel", "coverage", "DistAcc25", "precision", "halluc"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--outputs", default="outputs")
ap.add_argument("--out", default="results")
ap.add_argument("--backbones", nargs="+", default=["qwen", "smol"])
ap.add_argument("--n_boot", type=int, default=10_000)
a = ap.parse_args()

frames = {f["frame"]: f for f in json.load(open(os.path.join(a.data, "frames_test.json")))}
rep, md = {}, ["# C2cal: C2 with calibrated supplied distances (post hoc, not pre-registered)\n"]
for bb in a.backbones:
    recs = {c: load_jsonl(os.path.join(a.outputs, f"{bb}_{c}.jsonl")) for c in ("C1", "C2", "C2cal")
            if os.path.exists(os.path.join(a.outputs, f"{bb}_{c}.jsonl"))}
    if "C2cal" not in recs:
        continue
    ids = set.intersection(*[{r["frame"] for r in v} for v in recs.values()]) & set(frames)
    r, fails = {}, {}
    for c, v in recs.items():
        fn, f = vlm_preds(v)
        r[c] = score(frames, ids, fn)     # the counter is filled while scoring
        fails[c] = f[0]
    common = common_set(r)
    scenes, _ = scene_stats(r["C1"])
    counts = bootstrap_counts(len(scenes), a.n_boot)
    tab = {}
    for c, rs in r.items():
        _, S = scene_stats(rs, common)
        b = boot_all(S, counts)
        pt = metrics_from_sums(S.sum(0))
        tab[c] = {m: dict(point=pt[m], lo=ci(b[m])[0], hi=ci(b[m])[1]) for m in METRICS}
    rel = lambda rs: [abs(x.matches[g.gid][0] - g.d) / g.d for x in rs for g in x.gts if g.gid in x.matches and (x.frame, g.gid) in common]
    med = {c: float(np.median(rel(rs))) for c, rs in r.items()}
    d = dict(n_frames=len(ids), common_objects=len(common), parse_failures=fails, table=tab, median_absrel=med)
    d["C1_to_C2cal"] = paired_diff(r["C1"], r["C2cal"], "AbsRel", common, a.n_boot, relative=True)
    d["C2_to_C2cal"] = paired_diff(r["C2"], r["C2cal"], "AbsRel", common, a.n_boot, relative=True)
    d["coverage_diff_vs_C1"] = paired_diff(r["C2cal"], r["C1"], "coverage", None, a.n_boot)
    d["precision_diff_vs_C1"] = paired_diff(r["C2cal"], r["C1"], "precision", None, a.n_boot)
    d["halluc_diff_vs_C1"] = paired_diff(r["C2cal"], r["C1"], "halluc", None, a.n_boot)
    st, su = copy_pairs(recs["C2cal"])
    d["copy"] = copy_stats(st, su) if len(st) else None
    # the pre-registered H2 rule applied to C2cal, reported as post hoc (latency is that of C2: the scale factor adds none)
    x = d["C1_to_C2cal"]
    d["H2_rule_applied_to_C2cal"] = dict(passed=bool(x["lo"] >= MIN_REL_REDUCTION and d["coverage_diff_vs_C1"]["lo"] >= -MARGIN
                                         and d["precision_diff_vs_C1"]["lo"] >= -MARGIN and d["halluc_diff_vs_C1"]["hi"] <= MARGIN))
    rep[bb] = d
    md += [f"\n## {NICE.get(bb, bb)}: {len(ids)} frames, {len(common)} objects in the common set of C1, C2 and C2cal\n",
           "| condition | AbsRel [95% CI] | coverage % | Dist-Acc@25 % | precision % | halluc % | median AbsRel |", "|---|---|---|---|---|---|---|"]
    for c in tab:
        t = tab[c]
        md.append(f"| {c} | {t['AbsRel']['point']:.3f} [{t['AbsRel']['lo']:.3f}, {t['AbsRel']['hi']:.3f}] | " +
                  " | ".join(f"{100 * t[m]['point']:.1f}" for m in METRICS[1:]) + f" | {med[c]:.3f} |")
    f_ = lambda y: f"{100 * y['point']:.1f}% (95% CI {100 * y['lo']:.1f} to {100 * y['hi']:.1f})"
    md += [f"\nRelative AbsRel reduction C1 to C2cal: {f_(d['C1_to_C2cal'])}; C2 to C2cal: {f_(d['C2_to_C2cal'])}.",
           f"C2cal minus C1 (points): coverage {100*d['coverage_diff_vs_C1']['point']:.1f}, precision {100*d['precision_diff_vs_C1']['point']:.1f}, hallucination {100*d['halluc_diff_vs_C1']['point']:.1f}.",
           f"Copy error of C2cal: median {d['copy']['median'] if d['copy'] else float('nan'):.3f} over {d['copy']['n'] if d['copy'] else 0} pairs. Parse failures: {fails}.",
           f"Pre-registered H2 rule applied to C2cal: {'holds' if d['H2_rule_applied_to_C2cal']['passed'] else 'does not hold'} (post hoc)."]
open(os.path.join(a.out, "c2cal.md"), "w").write("\n".join(md) + "\n")
json.dump(rep, open(os.path.join(a.out, "c2cal.json"), "w"), indent=1, default=float)
print("\n".join(md))
