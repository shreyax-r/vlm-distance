"""Turns raw outputs into the main results table, the four hypothesis decisions and the breakdowns.

Everything here is CPU-only and deterministic, so the table in the paper is reproducible from the
shipped outputs without a GPU:  python scripts/analyze.py
"""
import json
import os
import zlib
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import bearing_from_clock_hour, clock_from_bearing, wrap_deg
from .metrics import (GT, bootstrap_counts, ci, common_set, match_frame, metrics_from_sums, paired_diff,
                      scene_stats, summarise)
from .parse import parse_answer

VLM_CONDS = ["C0", "C1", "C2", "C3", "C5"]
NICE = {"qwen": "Qwen2.5-VL-3B", "smol": "SmolVLM2-2.2B"}
METRICS = ["AbsRel", "coverage", "DistAcc25", "DirAcc15", "Recall3m", "precision", "halluc"]
# Margins fixed before testing (Sec. 1 of the paper)
MIN_REL_REDUCTION, MARGIN, MAX_LATENCY_S = 0.25, 0.02, 1.0
LORA_MIN_REL_REDUCTION = 0.10
COPY_MEDIAN_MAX, COPY_UPPER_MAX = 0.10, 0.15


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gts_of(fr):
    return [GT(i, c, d, t) for i, (c, d, t) in enumerate(fr["gts"])]


def frame_rng(frame):
    return np.random.default_rng(zlib.crc32(frame.encode()))   # same tie-breaks in every condition


def preds_from_lines(lines):
    """C4 prints S as the answer, so distances are the 1-decimal values the text carries."""
    return [dict(cls=l["cls"], d=round(l["d"], 1), theta=30.0 * l["clock"]) for l in lines]


def score(frames, frame_ids, pred_fn, distance_aware=False):
    out = []
    for fid in sorted(frame_ids):
        fr = frames[fid]
        out.append(match_frame(fid, fr["scene"], gts_of(fr), set(fr["classes_present"]), pred_fn(fid),
                               frame_rng(fid), distance_aware))
    return out


def vlm_preds(recs):
    by = {r["frame"]: r for r in recs}
    fails = [0]

    def fn(fid):
        entries, ok = parse_answer(by[fid]["text"])
        fails[0] += (not ok)
        return entries
    return fn, fails


def class_medians(train_frames):
    d = defaultdict(list)
    for fr in train_frames:
        for c, dist, _ in fr["gts"]:
            d[c].append(dist)
    return {c: float(np.median(v)) for c, v in d.items()}


def filter_results(results, keep):
    """Keep ground-truth objects with keep(frame_id, gt) true; precision and hallucination are not
    meaningful on a filtered set and should not be read from it."""
    out = []
    for r in results:
        gts = [g for g in r.gts if keep(r.frame, g)]
        ids = {g.gid for g in gts}
        out.append(replace(r, gts=gts, matches={k: v for k, v in r.matches.items() if k in ids}))
    return out


def boot_all(S, counts):
    T = counts @ S
    rows = [metrics_from_sums(t) for t in T]
    return {m: np.array([r[m] for r in rows]) for m in METRICS}


def fmt(x, lo=None, hi=None, pct=False):
    s = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return s(x) if lo is None else f"{s(x)} [{s(lo)}, {s(hi)}]"


def validity(frames):
    """Output derived from the sensor boxes must score zero distance error and full recall (exact angles).
    `clock_ceiling` is the same output with bearings rounded to clock hours: matching is by angle only, so
    several same-class objects in one 30-degree sector can be paired wrongly even by a perfect answer. It is
    reported, not asserted: it is the best any clock-direction answer can do under this scorer."""
    def exact(fid):
        return [dict(cls=g.cls, d=g.d, theta=g.theta) for g in gts_of(frames[fid])]

    def clock(fid):
        return [dict(cls=g.cls, d=g.d, theta=bearing_from_clock_hour(clock_from_bearing(g.theta)[1]))
                for g in gts_of(frames[fid])]
    m = summarise(score(frames, list(frames), exact))
    ok = abs(m["AbsRel"]) < 1e-9 and m["Recall3m"] == 1.0 and m["halluc"] == 0.0
    return dict(metrics=m, passed=bool(ok), clock_ceiling=summarise(score(frames, list(frames), clock)))


def copy_pairs(recs):
    stated, supplied = [], []
    for r in recs:
        if not r.get("S"):
            continue
        entries, _ = parse_answer(r["text"])
        for cls in sorted({e["cls"] for e in entries} & {s["cls"] for s in r["S"]}):
            P = [e for e in entries if e["cls"] == cls]
            Q = [s for s in r["S"] if s["cls"] == cls]
            cost = np.abs(wrap_deg(np.array([[p["theta"] - 30.0 * q["clock"] for q in Q] for p in P])))
            for i, j in zip(*linear_sum_assignment(cost + 1e-9 * np.arange(cost.size).reshape(cost.shape))):
                stated.append(P[i]["d"])
                supplied.append(round(Q[j]["d"], 1))
    return np.array(stated), np.array(supplied)


def copy_stats(stated, supplied, seed=0):
    e = np.abs(stated - supplied) / supplied
    rng = np.random.default_rng(seed)
    meds = np.median(e[rng.integers(0, len(e), size=(2000, len(e)))], axis=1)
    return dict(n=int(len(e)), median=float(np.median(e)), upper95=float(np.percentile(meds, 97.5)))


def sensor_of(frame):
    return frame.split("/")[0]


def analyse(data_dir, cache_dir, outputs_dir, out_dir, backbones=("qwen", "smol"), n_boot=10_000):
    os.makedirs(out_dir, exist_ok=True)
    frames = {f["frame"]: f for f in json.load(open(os.path.join(data_dir, "frames_test.json")))}
    train = json.load(open(os.path.join(data_dir, "frames_train.json")))
    perc = {r["frame"]: r for r in load_jsonl(os.path.join(cache_dir, "test_perception.jsonl"))}
    medians = class_medians(train)

    recs = {}
    for bb in backbones:
        for c in VLM_CONDS:
            p = os.path.join(outputs_dir, f"{bb}_{c}.jsonl")
            if os.path.exists(p):
                recs[(bb, c)] = load_jsonl(p)
    if not recs:
        raise SystemExit(f"no outputs found in {outputs_dir}")
    ids = set.intersection(*[{r["frame"] for r in v} for v in recs.values()]) & set(perc) & set(frames)
    sub = {k: frames[k] for k in ids}
    report = dict(n_frames=len(ids), n_scenes=len({f["scene"] for f in sub.values()}),
                  n_gt=sum(len(f["gts"]) for f in sub.values()), validity=validity(sub))

    # conditions that need no VLM
    res = {}
    res["C4"] = score(frames, ids, lambda f: preds_from_lines(perc[f]["lines_pred"]))
    res["C4s"] = score(frames, ids, lambda f: preds_from_lines(perc[f]["lines_sensor"]))     # serialiser on sensor depth
    res["P"] = score(frames, ids, lambda f: [dict(cls=b[0], d=medians.get(b[0], 3.0), theta=0.0)
                                             for b in perc[f]["boxes"]])
    # AbsRel floor of the serialiser on sensor depth, with its 90th percentile
    rel = [abs(r.matches[g.gid][0] - g.d) / g.d for r in res["C4s"] for g in r.gts if g.gid in r.matches]
    report["floor"] = dict(median=float(np.median(rel)), mean=float(np.mean(rel)), p90=float(np.percentile(rel, 90)), n=len(rel))

    md_all, tex_rows = [], []
    for bb in backbones:
        conds = [c for c in VLM_CONDS if (bb, c) in recs]
        if not conds:
            continue
        r = {}
        fails = {}
        for c in conds:
            fn, f = vlm_preds(recs[(bb, c)])
            r[c] = score(frames, ids, fn)
            fails[c] = f[0]
        common = common_set({c: r[c] for c in conds})
        allres = {**r, "C4": res["C4"], "C4s": res["C4s"], "P": res["P"]}
        scenes, _ = scene_stats(r[conds[0]])
        counts = bootstrap_counts(len(scenes), n_boot)
        table = {}
        for name, rs in allres.items():
            _, S = scene_stats(rs, common)
            b = boot_all(S, counts)
            point = metrics_from_sums(S.sum(0))
            table[name] = {m: dict(point=point[m], lo=ci(b[m])[0], hi=ci(b[m])[1]) for m in METRICS}
        lat = {c: float(np.mean([x["latency_s"] for x in recs[(bb, c)] if x["frame"] in ids])) for c in conds}
        lat_file = os.path.join(out_dir, "latency.json")      # end-to-end, measured alone on the GPU (scripts/04_latency.py)
        if os.path.exists(lat_file):
            bl = json.load(open(lat_file)).get(bb, {})
            lat = {c: bl[c]["total_s"] if c in bl else lat[c] for c in conds}
        hyp = {}
        if {"C1", "C2"} <= set(conds):
            red = paired_diff(r["C1"], r["C2"], "AbsRel", common, n_boot, relative=True)
            d_cov = paired_diff(r["C2"], r["C1"], "coverage", None, n_boot)
            d_pre = paired_diff(r["C2"], r["C1"], "precision", None, n_boot)
            d_hal = paired_diff(r["C2"], r["C1"], "halluc", None, n_boot)
            dlat = lat["C2"] - lat["C1"]
            hyp["H2_depth_text_worth_adding"] = dict(
                rel_reduction=red, coverage_diff=d_cov, precision_diff=d_pre, halluc_diff=d_hal, latency_added_s=dlat,
                passed=bool(red["lo"] >= MIN_REL_REDUCTION and d_cov["lo"] >= -MARGIN and d_pre["lo"] >= -MARGIN
                            and d_hal["hi"] <= MARGIN and dlat <= MAX_LATENCY_S),
                reading="non-inferiority: the worse end of each 95% interval must lie within the 2-point margin")
        if "C2" in conds:
            st, su = copy_pairs(recs[(bb, "C2")])
            cs = copy_stats(st, su) if len(st) else dict(n=0, median=float("nan"), upper95=float("nan"))
            hyp["H3_copies_supplied_distances"] = dict(
                **cs, passed=bool(cs["n"] and cs["median"] <= COPY_MEDIAN_MAX and cs["upper95"] < COPY_UPPER_MAX))
        if {"C2", "C3"} <= set(conds):
            red = paired_diff(r["C2"], r["C3"], "AbsRel", common, n_boot, relative=True)
            d_hal = paired_diff(r["C3"], r["C2"], "halluc", None, n_boot)
            hyp["H4_lora_helps"] = dict(rel_reduction=red, halluc_diff=d_hal,
                                        passed=bool(red["lo"] >= LORA_MIN_REL_REDUCTION and d_hal["hi"] <= MARGIN))
        # sensitivity analyses (not part of the pre-registered tests): robust AbsRel and distance-aware matching
        def rels(rs, cm):
            return [abs(x.matches[g.gid][0] - g.d) / g.d for x in rs for g in x.gts
                    if g.gid in x.matches and (cm is None or (x.frame, g.gid) in cm)]
        sens = dict(median_absrel={n: float(np.median(v)) if (v := rels(rs, common)) else float("nan")
                                   for n, rs in allres.items()})
        rd = {c: score(frames, ids, vlm_preds(recs[(bb, c)])[0], distance_aware=True) for c in conds}
        cd = common_set(rd)
        sens["distance_aware"] = {c: summarise(rd[c], cd) for c in conds}
        sens["distance_aware_median_absrel"] = {c: float(np.median(v)) if (v := rels(rd[c], cd)) else float("nan")
                                                for c in conds}
        if {"C1", "C2"} <= set(conds):
            sens["distance_aware_rel_reduction_C1_C2"] = paired_diff(rd["C1"], rd["C2"], "AbsRel", cd, n_boot, relative=True)
        if {"C2", "C3"} <= set(conds):
            sens["distance_aware_rel_reduction_C2_C3"] = paired_diff(rd["C2"], rd["C3"], "AbsRel", cd, n_boot, relative=True)
        # post hoc, labelled as such: pairwise common sets (objects matched in the two compared conditions only)
        for a_, b_ in (("C1", "C2"), ("C2", "C3")):
            if {a_, b_} <= set(conds):
                pc = common_set({a_: r[a_], b_: r[b_]})
                x = paired_diff(r[a_], r[b_], "AbsRel", pc, n_boot, relative=True)
                sens[f"pairwise_common_rel_reduction_{a_}_{b_}"] = dict(x, n_objects=len(pc))
        sens["absrel_all_matched"] = {c: summarise(r[c], None)["AbsRel"] for c in conds}
        report[bb] = dict(conditions=conds, common_objects=len(common), parse_failures=fails,
                          latency_s=lat, table=table, hypotheses=hyp, sensitivity=sens)

        # breakdowns (AbsRel, Dist-Acc, coverage with |G|)
        groups = {
            "range band": lambda f, g: "0.5-2 m" if g.d < 2 else "2-4 m" if g.d < 4 else "4-6 m",
            "sensor": lambda f, g: sensor_of(f),
            "class": lambda f, g: g.cls,
        }
        bd = report[bb]["breakdown"] = {}
        lines = [f"## {bb}: breakdowns (objects in the common set; AbsRel / Dist-Acc@25% / coverage)\n"]
        for gname, key in groups.items():
            labels = sorted({key(r_.frame, g) for r_ in r[conds[0]] for g in r_.gts})
            bd[gname] = {}
            lines += [f"\n### by {gname}\n", "| group | |G| | " + " | ".join(list(r) + ["C4"]) + " |",
                      "|---|---|" + "---|" * (len(r) + 1)]
            for lab in labels:
                row = []
                nG = 0
                for name, rs in {**r, "C4": res["C4"]}.items():
                    sel = filter_results(rs, lambda f, g, lab=lab: key(f, g) == lab)
                    m = summarise(sel, common)
                    nG = sum(len(x.gts) for x in sel)
                    row.append(f"{m['AbsRel']:.3f} / {100 * m['DistAcc25']:.0f}% / {100 * m['coverage']:.0f}%")
                    bd[gname].setdefault(lab, {})[name] = dict(AbsRel=m["AbsRel"], DistAcc25=m["DistAcc25"], coverage=m["coverage"], n_gt=nG)
                lines.append(f"| {lab} | {nG} | " + " | ".join(row) + " |")
        open(os.path.join(out_dir, f"breakdowns_{bb}.md"), "w").write("\n".join(lines) + "\n")

        header = "| condition | AbsRel | coverage % | Dist-Acc@25% % | Dir-Acc@15 % | Recall@3 m % | precision % | halluc % |"
        md = [f"## {bb} (n = {len(ids)} frames, {len(common)} objects in the common set)\n", header, "|---|" + "---|" * 7]
        for name in conds + ["C4", "C4s", "P"]:
            t = table[name]
            md.append(f"| {name} | " + " | ".join(
                fmt(t["AbsRel"]["point"], t["AbsRel"]["lo"], t["AbsRel"]["hi"]) if m == "AbsRel"
                else fmt(t[m]["point"], t[m]["lo"], t[m]["hi"], pct=True) for m in METRICS) + " |")
        md_all.append("\n".join(md))
        for name in conds + ["C4", "C4s", "P"]:
            t = table[name]
            tex_rows.append(f"{NICE.get(bb, bb)} & {name} & " + " & ".join(
                f"{t['AbsRel']['point']:.3f} {{\\scriptsize[{t['AbsRel']['lo']:.3f}, {t['AbsRel']['hi']:.3f}]}}" if m == "AbsRel"
                else f"{100 * t[m]['point']:.1f}" for m in METRICS) + r" \\")

    sl = ["# Sensitivity analyses (not pre-registered)\n"]
    for bb in backbones:
        sn = report.get(bb, {}).get("sensitivity")
        if not sn:
            continue
        sl += [f"\n## {bb}\n", "| condition | median AbsRel (angle-only matching) | AbsRel, distance-aware matching | median AbsRel, distance-aware |", "|---|---|---|---|"]
        for c in report[bb]["conditions"]:
            sl.append(f"| {c} | {sn['median_absrel'][c]:.3f} | {sn['distance_aware'][c]['AbsRel']:.3f} | {sn['distance_aware_median_absrel'][c]:.3f} |")
        sl.append("\nAbsRel over all matched objects (no common-set restriction): " + ", ".join(
            f"{c} {v:.3f}" for c, v in sn["absrel_all_matched"].items()))
        for k in ("distance_aware_rel_reduction_C1_C2", "distance_aware_rel_reduction_C2_C3",
                  "pairwise_common_rel_reduction_C1_C2", "pairwise_common_rel_reduction_C2_C3"):
            if k in sn:
                x = sn[k]
                extra = f", n={x['n_objects']} objects" if "n_objects" in x else ""
                sl.append(f"\n{k}: {100 * x['point']:.1f}% (95% CI {100 * x['lo']:.1f} to {100 * x['hi']:.1f}{extra})")
    open(os.path.join(out_dir, "sensitivity.md"), "w").write("\n".join(sl) + "\n")
    open(os.path.join(out_dir, "main_table.md"), "w").write("\n\n".join(md_all) + "\n")
    open(os.path.join(out_dir, "main_table.tex"), "w").write("\n".join(tex_rows) + "\n\\bottomrule\n")
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(out_dir, "hypotheses.tex"), "w").write(hypotheses_tex(report, backbones))
    return report


def hypotheses_tex(report, backbones):
    """Rows for the hypothesis table: one line per backbone and hypothesis, with the numbers behind the decision."""
    yn = lambda ok: r"\textbf{holds}" if ok else "does not hold"
    ci_ = lambda d: f"{100 * d['point']:.1f} [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"
    rows = []
    for bb in backbones:
        h = report.get(bb, {}).get("hypotheses", {})
        if "H2_depth_text_worth_adding" in h:
            x = h["H2_depth_text_worth_adding"]
            rows.append(f"{NICE.get(bb, bb)} & H2 depth text & AbsRel reduction C1$\\to$C2 {ci_(x['rel_reduction'])}\\%; "
                        f"coverage {ci_(x['coverage_diff'])}, precision {ci_(x['precision_diff'])}, halluc. {ci_(x['halluc_diff'])} pts; "
                        f"latency +{x['latency_added_s']:.2f} s & {yn(x['passed'])} \\\\")
        if "H3_copies_supplied_distances" in h:
            x = h["H3_copies_supplied_distances"]
            rows.append(f"{NICE.get(bb, bb)} & H3 copying & median copy error {100 * x['median']:.1f}\\%, 95\\% upper {100 * x['upper95']:.1f}\\% (n={x['n']}) & {yn(x['passed'])} \\\\")
        if "H4_lora_helps" in h:
            x = h["H4_lora_helps"]
            rows.append(f"{NICE.get(bb, bb)} & H4 LoRA & AbsRel reduction C2$\\to$C3 {ci_(x['rel_reduction'])}\\%; halluc. {ci_(x['halluc_diff'])} pts & {yn(x['passed'])} \\\\")
    return "\n".join(rows) + "\n\\bottomrule\n"
