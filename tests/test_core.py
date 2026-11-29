"""Checks that run on CPU with no dataset: synthetic scene, hand-built cases, bootstrap behaviour.

These are the Term-I validity checks (contribution 1) in code: output derived from sensor ground
truth must score zero distance error and full recall, and the serialiser applied to exact depth
gives the AbsRel floor.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from vlmdist.geometry import (bearing_from_clock_hour, clock_from_bearing, format_lines,
                              gt_front_distance, serialise_boxes, wrap_deg)
from vlmdist.metrics import (GT, common_set, copy_error, match_frame, paired_diff, summarise)
from vlmdist.parse import parse_answer
import scene as sc

I3 = np.eye(3)


def synthetic_frame():
    img, depth, oid, f = sc.render()
    K = np.array([[f, 0, sc.W / 2], [0, f, sc.H / 2], [0, 0, 1.0]])
    boxes = [(n, x0, y0, x1, y1) for n, x0, y0, x1, y1, _, _ in sc.boxes_2d(f)]
    gts = []
    for k, (n, cx, cz, hx, hy, hz, _) in enumerate(sc.OBJS):
        d, th = gt_front_distance((cx, cz), np.eye(2), (hx, hz))
        gts.append(GT(k, n, d, th))
    return depth, K, boxes, gts


def test_clock_conventions():
    assert clock_from_bearing(0)[1] == 12 and clock_from_bearing(-30)[1] == 11
    assert clock_from_bearing(30)[1] == 1 and clock_from_bearing(180)[1] == 6
    for hour in range(1, 13):
        assert clock_from_bearing(bearing_from_clock_hour(hour))[1] == hour
    for th in np.linspace(-160, 160, 81):
        c, hour = clock_from_bearing(th)
        assert abs(wrap_deg(th - bearing_from_clock_hour(hour))) <= 15 + 1e-9


def test_gt_front_distance():
    d, th = gt_front_distance((0, 5), np.eye(2), (1.0, 0.5))
    assert d == pytest.approx(4.5) and th == pytest.approx(0)
    assert gt_front_distance((0, 0.2), np.eye(2), (1.0, 0.5))[0] == 0  # camera inside the footprint
    a = np.deg2rad(45)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    d, _ = gt_front_distance((0, 5), R, (1.0, 0.5))
    assert 0 < d < 5


def test_serialiser_on_exact_depth_is_the_floor():
    depth, K, boxes, gts = synthetic_frame()
    lines = serialise_boxes(depth, boxes, K, I3)
    assert [r["cls"] for r in lines] == ["chair", "table", "sofa"]  # nearest first
    by_cls = {g.cls: g for g in gts}
    rel = [abs(r["d"] - by_cls[r["cls"]].d) / by_cls[r["cls"]].d for r in lines]
    print("AbsRel floor per object on exact depth:", [round(x, 4) for x in rel])
    assert max(rel) < 0.05
    text = format_lines(lines)
    assert "chair" in text and "o'clock" in text and "m," in text
    assert "m," not in format_lines(lines, with_distance=False)


def test_ground_truth_derived_output_scores_perfectly():
    depth, K, boxes, gts = synthetic_frame()
    preds = []
    for g in gts:
        _, hour = clock_from_bearing(g.theta)
        preds.append(dict(cls=g.cls, d=g.d, theta=bearing_from_clock_hour(hour)))
    res = match_frame("f0", "s0", gts, {g.cls for g in gts}, preds, np.random.default_rng(0))
    m = summarise([res])
    assert m["AbsRel"] == pytest.approx(0, abs=1e-12)
    assert m["coverage"] == 1 and m["Recall3m"] == 1 and m["precision"] == 1
    assert m["halluc"] == 0 and m["DirAcc15"] == 1 and m["DistAcc25"] == 1


def test_matching_wraps_angles_and_counts_hallucinations():
    gts = [GT(0, "chair", 2.0, 175.0), GT(1, "chair", 3.0, -175.0)]
    preds = [dict(cls="chair", d=2.1, theta=-175.0), dict(cls="chair", d=3.3, theta=175.0),
             dict(cls="bed", d=1.0, theta=0.0)]
    res = match_frame("f", "s", gts, {"chair"}, preds, np.random.default_rng(0))
    assert res.matches[0][0] == pytest.approx(3.3) and res.matches[1][0] == pytest.approx(2.1)
    assert res.n_pred == 3 and res.n_halluc == 1


def test_common_set_and_missed_objects_count_against_accuracy():
    gts = [GT(0, "chair", 2.0, 0.0), GT(1, "sofa", 4.0, 30.0)]
    full = match_frame("f", "s", gts, {"chair", "sofa"},
                       [dict(cls="chair", d=2.0, theta=0.0), dict(cls="sofa", d=4.0, theta=30.0)],
                       np.random.default_rng(0))
    part = match_frame("f", "s", gts, {"chair", "sofa"}, [dict(cls="chair", d=2.0, theta=0.0)],
                       np.random.default_rng(0))
    assert common_set({"a": [full], "b": [part]}) == {("f", 0)}
    assert summarise([part])["DistAcc25"] == 0.5  # divided by |G|, a missed object is wrong


def _population(n_scenes, rel_err, seed):
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_scenes):
        gts, preds = [], []
        for j in range(4):
            d = rng.uniform(1, 6)
            gts.append(GT(j, "chair", d, 0.0))
        # same object order and angles, so matching is trivial; spread angles to avoid ties
        for j, g in enumerate(gts):
            g.theta = 10.0 * j
            preds.append(dict(cls="chair", d=g.d * (1 + rel_err * rng.choice([-1, 1])), theta=10.0 * j))
        out.append(match_frame(f"f{s}", f"s{s}", gts, {"chair"}, preds, np.random.default_rng(s)))
    return out


def test_paired_bootstrap_detects_a_real_reduction_and_a_null():
    a, b = _population(80, 0.20, 1), _population(80, 0.10, 1)
    r = paired_diff(a, b, "AbsRel", relative=True, n_boot=2000)
    assert r["point"] == pytest.approx(0.5, abs=0.02) and r["lo"] > 0.25
    null = paired_diff(a, a, "AbsRel", relative=True, n_boot=500)
    assert null["point"] == 0 and null["lo"] == 0 == null["hi"]


def test_copy_error():
    out = copy_error([2.0, 3.0, 4.1], [2.0, 3.0, 4.0])
    assert out["median"] == 0 and out["upper95"] >= 0


def test_parser():
    good = '```json\n{"obstacles": [{"obj": "Couch", "d": 2.4, "o": 12}, {"obj": "chair", "d": 3, "o": 1}]}\n```'
    e, ok = parse_answer(good)
    assert ok and [x["cls"] for x in e] == ["sofa", "chair"] and e[1]["theta"] == 30.0
    assert parse_answer("I see a chair")[0] == [] and parse_answer("I see a chair")[1] is False
    e, ok = parse_answer('[{"obj": "lamp", "d": 1, "o": 3}, {"obj": "bed", "d": -1, "o": 3}, {"obj": "bed", "d": 2, "o": 13}]')
    assert ok and e == []  # unknown class, non-positive distance, invalid clock all dropped


def test_convention_check_detects_wrong_convention():
    import numpy as np
    from vlmdist.geometry import pixel_to_upright, horizontal_polar
    from vlmdist.sunrgbd import convention_errors, project_centre, _tail
    assert _tail("/n/SUNRGBD/kv1/NYUdata/NYU0001/") == "kv1/NYUdata/NYU0001"
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    Rt = np.eye(3)
    centre = pixel_to_upright(400, 200, 3.0, K, Rt)
    u, v, z = project_centre(centre, K, Rt)
    assert abs(u - 400) < 1e-6 and abs(v - 200) < 1e-6 and abs(z - 3) < 1e-9
    dep = np.full((480, 640), 3.0)
    d = horizontal_polar(centre)[0]
    fr = dict(K=K.tolist(), Rtilt=Rt.tolist(), gts=[["chair", d, 0.0]], centres=[list(centre)])
    assert np.median(convention_errors([fr], lambda f: dep)) < 1e-6
    bad = dict(fr, centres=[[centre[1], centre[0], centre[2]]])        # swapped axes
    e = convention_errors([bad], lambda f: dep)
    assert (not e) or np.median(e) > 0.1


def test_inside_fraction_detects_wrong_axes():
    import numpy as np
    from vlmdist.geometry import pixel_to_upright
    from vlmdist.sunrgbd import inside_fraction
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    Rt = np.eye(3)
    centre = pixel_to_upright(400, 200, 3.0, K, Rt)
    dep = np.full((480, 640), 3.0)
    box = dict(c=list(centre), basis=np.eye(3).tolist(), h=[0.5, 0.5, 0.5])
    fr = dict(K=K.tolist(), Rtilt=Rt.tolist(), boxes=[box])
    assert inside_fraction([fr], lambda f: dep)[0] == 1.0
    bad = dict(fr, boxes=[dict(box, c=[centre[1], centre[0], centre[2]])])
    f = inside_fraction([bad], lambda f: dep)[0]
    assert not (f > 0.4)   # nan (projects outside the image) or low


def test_parser_accepts_units_and_oclock_text():
    from vlmdist.parse import parse_answer
    t = '```json\n[{"obj": "table", "d": "1.8 m", "o": "12 o\'clock"}, {"obj": "sofa", "d": 1.9, "o": 11}, {"obj": "chair", "d": "about 150 cm", "o": "2 oclock"}]\n```'
    e, ok = parse_answer(t)
    assert ok and [x["cls"] for x in e] == ["table", "sofa", "chair"]
    assert abs(e[0]["d"] - 1.8) < 1e-9 and e[0]["theta"] == 0.0 and e[1]["theta"] == -30.0
    assert abs(e[2]["d"] - 1.5) < 1e-9 and e[2]["theta"] == 60.0
    assert parse_answer('[{"obj": "chair", "d": "far", "o": 3}]')[0] == []
