"""Step 6 (exploratory, CPU only). Template baselines on all test frames, detector settings, depth calibration,
error analysis. Everything here is post hoc and labelled so in the paper; the pre-registered tests are untouched.

  python scripts/06_extras_analyze.py            # needs cache/extras_val.jsonl and cache/extras_test.jsonl
Writes results/extras.md, results/extras.json, figs/fig_extras.pdf.

Selection rule, fixed before looking at test results: the detector setting is the one with the best F1 of
Dist-Acc@25% and precision on the 300 validation frames; the depth calibration is fitted on the same frames.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vlmdist.analysis import boot_all, class_medians, load_jsonl, preds_from_lines, score
from vlmdist.metrics import bootstrap_counts, ci, metrics_from_sums, scene_stats, summarise
from vlmdist.selection import load_split

METRICS = ["AbsRel", "coverage", "DistAcc25", "precision", "halluc"]


def f1(r):
    a, b = r["DistAcc25"], r["precision"]
    return 2 * a * b / (a + b) if a + b else 0.0


def calib_fit(frames, ids, cache):
    """(scale, a, b): median ratio GT/pred, and log-log line log g = a + b log p, fitted on matched objects."""
    rs = score(frames, ids, lambda f: preds_from_lines(cache[f]["lines_pred"]))
    p, g = [], []
    for r in rs:
        for x in r.gts:
            if x.gid in r.matches:
                p.append(r.matches[x.gid][0]); g.append(x.d)
    p, g = np.array(p), np.array(g)
    b, a = np.polyfit(np.log(p), np.log(g), 1)
    return float(np.median(g / p)), float(a), float(b), len(p)


def apply(lines, kind, par):
    out = []
    for l in lines:
        d = l["d"]
        d = d * par[0] if kind == "scale" else float(np.exp(par[1] + par[2] * np.log(d))) if kind == "loglog" else d
        out.append(dict(l, d=d))
    return out


def row(rs, counts, scenes_n):
    _, S = scene_stats(rs, None)
    b = boot_all(S, counts)
    pt = metrics_from_sums(S.sum(0))
    return {m: dict(point=pt[m], lo=ci(b[m])[0], hi=ci(b[m])[1]) for m in METRICS}


def fmt_row(name, t):
    return f"| {name} | {t['AbsRel']['point']:.3f} [{t['AbsRel']['lo']:.3f}, {t['AbsRel']['hi']:.3f}] | " + " | ".join(
        f"{100 * t[m]['point']:.1f}" for m in METRICS[1:]) + " |"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figs")
    ap.add_argument("--n_boot", type=int, default=10_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.figs, exist_ok=True)

    vfr = {f["frame"]: f for f in load_split(a.data, "val", 0)}
    tfr = {f["frame"]: f for f in json.load(open(os.path.join(a.data, "frames_test.json")))}
    train = json.load(open(os.path.join(a.data, "frames_train.json")))
    med = class_medians(train)
    vc = {r["frame"]: r["cfg"] for r in load_jsonl(os.path.join(a.cache, "extras_val.jsonl"))}
    tc = {r["frame"]: r["cfg"] for r in load_jsonl(os.path.join(a.cache, "extras_test.jsonl"))}
    vids, tids = sorted(set(vc) & set(vfr)), sorted(set(tc) & set(tfr))
    cfgs = sorted(next(iter(vc.values())))
    md = ["# Exploratory template-only analyses (post hoc, not pre-registered)\n",
          f"Validation frames: {len(vids)}. Test frames: {len(tids)} ({len({tfr[i]['scene'] for i in tids})} scenes, "
          f"{sum(len(tfr[i]['gts']) for i in tids)} objects). AbsRel here is over all matched objects of each condition.\n"]
    rep = dict(n_val=len(vids), n_test=len(tids))

    # 1. detector setting chosen on validation
    md += ["\n## Detector settings on validation frames (C4, predicted depth)\n", "| setting | boxes/frame | AbsRel | coverage % | Dist-Acc@25 % | precision % | halluc % | F1(Dist-Acc, precision) |", "|---|---|---|---|---|---|---|---|"]
    vsel = {}
    for c in cfgs:
        m = summarise(score(vfr, vids, lambda f, c=c: preds_from_lines(vc[f][c]["lines_pred"])))
        nb = np.mean([vc[f][c]["n_boxes"] for f in vids])
        vsel[c] = f1(m)
        md.append(f"| {c} | {nb:.1f} | {m['AbsRel']:.3f} | {100*m['coverage']:.1f} | {100*m['DistAcc25']:.1f} | {100*m['precision']:.1f} | {100*m['halluc']:.1f} | {vsel[c]:.3f} |")
    best = max(vsel, key=vsel.get)
    md.append(f"\nSelected on validation: **{best}** (main study used t0.3_n0.0).")
    rep["selected"] = best

    # 2. depth calibration fitted on validation (default setting)
    base = "t0.3_n0.0"
    scale, ia, ib, nfit = calib_fit(vfr, vids, {f: dict(lines_pred=vc[f][base]["lines_pred"]) for f in vids})
    md.append(f"\n## Depth calibration fitted on validation ({nfit} matched objects)\n\nscale factor (median GT/predicted) = {scale:.3f}; log-log fit: log d* = {ia:.3f} + {ib:.3f} log d_hat.")
    rep["calibration"] = dict(scale=scale, loglog_a=ia, loglog_b=ib, n=nfit)
    par = (scale, ia, ib)

    # 3. test: template conditions on all frames
    scenes = sorted({tfr[i]["scene"] for i in tids})
    counts = bootstrap_counts(len(scenes), a.n_boot)
    md += ["\n## Test frames: template conditions (no VLM)\n", "| condition | AbsRel [95% CI] | coverage % | Dist-Acc@25 % | precision % | halluc % |", "|---|---|---|---|---|---|"]
    test = {}
    def add(name, fn):
        rs = score(tfr, tids, fn)
        test[name] = row(rs, counts, len(scenes)); md.append(fmt_row(name, test[name])); return rs
    for c in sorted({base, best}):
        add(f"C4 [{c}]", lambda f, c=c: preds_from_lines(tc[f][c]["lines_pred"]))
        add(f"C4s sensor depth [{c}]", lambda f, c=c: preds_from_lines(tc[f][c]["lines_sensor"]))
        add(f"P class-median prior [{c}]", lambda f, c=c: [dict(cls=b[0], d=med.get(b[0], 3.0), theta=0.0) for b in tc[f][c]["boxes"]])
    r_base = None
    for kind in ("scale", "loglog"):
        add(f"C4 + {kind} calibration [{base}]", lambda f, k=kind: preds_from_lines(apply(tc[f][base]["lines_pred"], k, par)))
    for c in cfgs:
        if c not in (base, best):
            add(f"C4 [{c}]", lambda f, c=c: preds_from_lines(tc[f][c]["lines_pred"]))
    rep["test"] = test

    # 4. error analysis on the main setting
    rs = score(tfr, tids, lambda f: preds_from_lines(tc[f][base]["lines_pred"]))
    n_pred = sum(r.n_pred for r in rs); n_tp = sum(len(r.matches) for r in rs)
    n_abs = sum(r.n_halluc for r in rs); n_extra = n_pred - n_tp - n_abs
    n_gt = sum(len(r.gts) for r in rs)
    md += ["\n## Where the template's predictions go (default setting, test frames)\n",
           f"predictions {n_pred}: matched {n_tp} ({100*n_tp/n_pred:.1f}%), extra objects of a class that is in the frame (duplicates or wrong place) {n_extra} ({100*n_extra/n_pred:.1f}%), class absent from the frame {n_abs} ({100*n_abs/n_pred:.1f}%). Ground-truth objects {n_gt}, missed {n_gt-n_tp} ({100*(n_gt-n_tp)/n_gt:.1f}%)."]
    rep["failure"] = dict(n_pred=n_pred, matched=n_tp, extra_present=n_extra, absent=n_abs, n_gt=n_gt)
    bins = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6.0)]
    bias = {}
    rs_s = score(tfr, tids, lambda f: preds_from_lines(tc[f][base]["lines_sensor"]))
    md += ["\n### Predicted / true distance by true-distance bin (median ratio; 1.0 = unbiased)\n", "| bin (m) | n | C4 predicted depth | C4s sensor depth |", "|---|---|---|---|"]
    for lo, hi in bins:
        row_ = []
        for name, R in (("C4", rs), ("C4s", rs_s)):
            q = [r.matches[g.gid][0] / g.d for r in R for g in r.gts if g.gid in r.matches and lo <= g.d < hi]
            row_.append((len(q), float(np.median(q)) if q else float("nan"), [float(np.percentile(q, 25)) if q else float("nan"), float(np.percentile(q, 75)) if q else float("nan")]))
        bias[f"{lo}-{hi}"] = dict(C4=row_[0], C4s=row_[1])
        md.append(f"| {lo}-{hi} | {row_[0][0]} | {row_[0][1]:.2f} | {row_[1][1]:.2f} |")
    rep["bias"] = bias

    # 5. consistency with the main study's cache
    mc = os.path.join(a.cache, "test_perception.jsonl")
    if os.path.exists(mc):
        old = {r["frame"]: r for r in load_jsonl(mc)}
        diffs, same = [], 0
        for f in sorted(set(old) & set(tc)):
            A, B = old[f]["lines_pred"], tc[f][base]["lines_pred"]
            same += len(A) == len(B)
            diffs += [abs(x["d"] - y["d"]) for x, y in zip(A, B)]
        md.append(f"\nConsistency check against the main study's cached perception ({len(set(old)&set(tc))} frames): same number of lines in {same} frames, max |distance difference| {max(diffs) if diffs else float('nan'):.2e} m.")
    open(os.path.join(a.out, "extras.md"), "w").write("\n".join(md) + "\n")
    json.dump(rep, open(os.path.join(a.out, "extras.json"), "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    xs = np.arange(len(bins))
    for name, col, off in (("C4", "#1f77b4", -0.12), ("C4s", "#d95f02", 0.12)):
        ys = [bias[f"{lo}-{hi}"][name][1] for lo, hi in bins]
        e = [[y - bias[f"{lo}-{hi}"][name][2][0] for y, (lo, hi) in zip(ys, bins)], [bias[f"{lo}-{hi}"][name][2][1] - y for y, (lo, hi) in zip(ys, bins)]]
        ax[0].errorbar(xs + off, ys, yerr=e, fmt="o", color=col, capsize=2, label={"C4": "predicted depth", "C4s": "sensor depth"}[name])
    ax[0].axhline(1, color="k", lw=0.6); ax[0].set_xticks(xs); ax[0].set_xticklabels([f"{lo}-{hi}" for lo, hi in bins], fontsize=7)
    ax[0].set_xlabel("true distance (m)", fontsize=8); ax[0].set_ylabel("stated / true (median, IQR)", fontsize=8); ax[0].legend(fontsize=7); ax[0].tick_params(labelsize=7)
    vals = [n_tp, n_extra, n_abs]; lab = ["matched", "extra, class\nin frame", "class not\nin frame"]
    ax[1].bar(lab, [100 * v / n_pred for v in vals], color=["#2ca02c", "#e6a100", "#c0392b"])
    ax[1].set_ylabel("% of template predictions", fontsize=8); ax[1].tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(a.figs, "fig_extras.pdf"))
    print("\n".join(md))
