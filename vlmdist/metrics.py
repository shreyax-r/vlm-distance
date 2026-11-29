"""Matching, metrics and scene bootstrap, as defined in Sec. 4 of the paper.

A frame result records, for one frame and one condition, which ground-truth objects were matched
and what was stated. Everything is summed per scene, so the bootstrap over scenes is a matrix product.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import wrap_deg

DIST_TOL = 0.25      # Dist-Acc@25%
DIR_TOL = 15.0       # Dir-Acc@15 deg
RECALL_RANGE = 3.0   # Recall@3 m
RECALL_ANGLE = 30.0  # and |theta*| <= 30 deg


@dataclass
class GT:
    gid: int
    cls: str
    d: float
    theta: float


@dataclass
class FrameResult:
    frame: str
    scene: str
    gts: list                                         # list[GT], objects in range and field of view
    classes_present: set                              # all annotated classes in the frame (for hallucination)
    matches: dict = field(default_factory=dict)       # gid -> (d_hat, theta_hat)
    n_pred: int = 0
    n_halluc: int = 0


def match_frame(frame, scene, gts, classes_present, preds, rng, distance_aware=False):
    """Hungarian matching within each class on angular cost (optionally plus |d_hat - d*|).

    Ties are broken by a tiny random jitter drawn from `rng` (classes visited in sorted order, so the result does not
    depend on Python's per-process string hashing), so no ground-truth distance is used
    unless `distance_aware` is set (the sensitivity analysis).
    """
    res = FrameResult(frame, scene, list(gts), set(classes_present), n_pred=len(preds))
    res.n_halluc = sum(1 for p in preds if p["cls"] not in classes_present)
    for cls in sorted({g.cls for g in gts} & {p["cls"] for p in preds}):   # sorted: same jitter for every run
        G = [g for g in gts if g.cls == cls]
        P = [p for p in preds if p["cls"] == cls]
        cost = np.abs(wrap_deg(np.array([[p["theta"] - g.theta for g in G] for p in P])))
        if distance_aware:
            cost = cost + np.abs(np.array([[p["d"] - g.d for g in G] for p in P]))
        cost = cost + rng.uniform(0, 1e-6, cost.shape)
        for i, j in zip(*linear_sum_assignment(cost)):
            res.matches[G[j].gid] = (P[i]["d"], P[i]["theta"])
    return res


STAT_COLS = ["n_gt", "n_matched", "n_pred", "n_halluc", "n_common", "sum_absrel", "n_dist_ok",
             "n_dir_ok", "n_recall_gt", "n_recall_hit"]


def scene_stats(results, common=None):
    """Per-scene sufficient statistics. `common` is a set of (frame, gid) restricting AbsRel and
    Dist-Acc to objects matched in every compared condition; None means no restriction."""
    scenes = sorted({r.scene for r in results})
    index = {s: i for i, s in enumerate(scenes)}
    S = np.zeros((len(scenes), len(STAT_COLS)))
    c = {k: i for i, k in enumerate(STAT_COLS)}
    for r in results:
        row = S[index[r.scene]]
        row[c["n_gt"]] += len(r.gts)
        row[c["n_pred"]] += r.n_pred
        row[c["n_halluc"]] += r.n_halluc
        for g in r.gts:
            in_recall = g.d <= RECALL_RANGE and abs(g.theta) <= RECALL_ANGLE
            row[c["n_recall_gt"]] += in_recall
            if g.gid not in r.matches:
                continue
            d_hat, th_hat = r.matches[g.gid]
            row[c["n_matched"]] += 1
            row[c["n_recall_hit"]] += in_recall
            row[c["n_dir_ok"]] += abs(wrap_deg(th_hat - g.theta)) <= DIR_TOL
            rel = abs(d_hat - g.d) / g.d
            row[c["n_dist_ok"]] += rel <= DIST_TOL      # Dist-Acc counts every matched object, over |G| (as in the paper)
            if common is None or (r.frame, g.gid) in common:
                row[c["n_common"]] += 1                  # AbsRel is over the common set only
                row[c["sum_absrel"]] += rel
    return scenes, S


def common_set(results_by_condition):
    """(frame, gid) pairs matched in every condition passed in."""
    sets = [{(r.frame, g) for r in rs for g in r.matches} for rs in results_by_condition.values()]
    return set.intersection(*sets) if sets else set()


def metrics_from_sums(t):
    """t: summed STAT_COLS vector -> dict of metrics."""
    c = {k: t[i] for i, k in enumerate(STAT_COLS)}
    div = lambda a, b: float(a / b) if b else float("nan")
    return dict(
        AbsRel=div(c["sum_absrel"], c["n_common"]),
        coverage=div(c["n_matched"], c["n_gt"]),
        DistAcc25=div(c["n_dist_ok"], c["n_gt"]),
        DirAcc15=div(c["n_dir_ok"], c["n_gt"]),
        Recall3m=div(c["n_recall_hit"], c["n_recall_gt"]),
        precision=div(c["n_matched"], c["n_pred"]),
        halluc=div(c["n_halluc"], c["n_pred"]),
    )


def summarise(results, common=None):
    _, S = scene_stats(results, common)
    return metrics_from_sums(S.sum(0))


def bootstrap_counts(n_scenes, n_boot=10_000, seed=0):
    """(n_boot, n_scenes) matrix of how often each scene is drawn; shared across conditions so
    comparisons are paired."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_boot, n_scenes))
    counts = np.zeros((n_boot, n_scenes), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], idx), 1)
    return counts


def boot_metric(S, counts, name):
    """Bootstrap distribution of one metric from per-scene stats S (scenes x cols)."""
    T = counts @ S
    return np.array([metrics_from_sums(t)[name] for t in T])


def ci(x, level=0.95):
    lo, hi = np.nanpercentile(x, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_diff(results_a, results_b, name, common=None, n_boot=10_000, seed=0, relative=False):
    """Paired bootstrap of metric(a) - metric(b), or the relative reduction (a - b) / a if `relative`.
    Both result lists must cover the same scenes."""
    sa, Sa = scene_stats(results_a, common)
    sb, Sb = scene_stats(results_b, common)
    assert sa == sb, "conditions cover different scenes"
    counts = bootstrap_counts(len(sa), n_boot, seed)
    xa, xb = boot_metric(Sa, counts, name), boot_metric(Sb, counts, name)
    point_a, point_b = metrics_from_sums(Sa.sum(0))[name], metrics_from_sums(Sb.sum(0))[name]
    if relative:
        x, point = (xa - xb) / xa, (point_a - point_b) / point_a
    else:
        x, point = xa - xb, point_a - point_b
    return dict(point=float(point), lo=ci(x)[0], hi=ci(x)[1])


def copy_error(stated, supplied):
    """Median and 95% bootstrap upper limit of |d_hat - d_S| / d_S between a stated distance and the
    supplied line it reproduces. Both are lists of floats aligned one-to-one."""
    stated, supplied = np.asarray(stated, float), np.asarray(supplied, float)
    e = np.abs(stated - supplied) / supplied
    rng = np.random.default_rng(0)
    meds = np.median(e[rng.integers(0, len(e), size=(2000, len(e)))], axis=1)
    return dict(median=float(np.median(e)), upper95=float(np.percentile(meds, 97.5)))
