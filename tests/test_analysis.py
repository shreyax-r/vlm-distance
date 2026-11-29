"""End-to-end check of the analysis path on fabricated runs. The numbers here are fake by construction:
this only proves the code path (parsing, matching, common set, bootstrap, hypothesis logic) works."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from vlmdist.analysis import analyse
from vlmdist.geometry import clock_from_bearing


def fake_run(tmp, n_frames=120, seed=0):
    rng = np.random.default_rng(seed)
    classes = ["chair", "table", "sofa", "bed"]
    frames, perc = [], []
    for i in range(n_frames):
        sensor = ["kv1", "kv2", "realsense", "xtion"][i % 4]
        fid = f"{sensor}/scene{i // 2}/frame{i}"
        gts, lines = [], []
        for j in range(3):
            d, th = float(rng.uniform(1, 5.5)), float(-30 + 30 * j + rng.uniform(-5, 5))
            gts.append([classes[j], d, th])
            if rng.random() < 0.9:
                c, hour = clock_from_bearing(th)
                lines.append(dict(cls=classes[j], d=d * (1 + rng.normal(0, 0.06)), theta=th, clock=c, hour=hour, src=j))
        frames.append(dict(frame=fid, scene=f"{sensor}/scene{i // 2}", gts=gts, classes_present=classes[:3]))
        sensor_lines = [dict(l, d=gts[l["src"]][1]) for l in lines]
        perc.append(dict(frame=fid, boxes=[[l["cls"], 0, 0, 1, 1] for l in lines], lines_pred=lines, lines_sensor=sensor_lines))
    os.makedirs(f"{tmp}/data"), os.makedirs(f"{tmp}/cache"), os.makedirs(f"{tmp}/outputs")
    train = [dict(frame=f"tr{i}", scene=f"tr{i}", gts=[["chair", 2.5, 0.0], ["sofa", 4.0, 10.0]], classes_present=["chair", "sofa"]) for i in range(20)]
    json.dump(frames, open(f"{tmp}/data/frames_test.json", "w"))
    json.dump(train, open(f"{tmp}/data/frames_train.json", "w"))
    with open(f"{tmp}/cache/test_perception.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in perc)

    def answer(p, kind):
        out = []
        gts = [fr for fr in frames if fr["frame"] == p["frame"]][0]["gts"]
        for l in p["lines_pred"]:
            true_d = gts[l["src"]][1]
            d = {"C0": true_d * 1.5, "C1": true_d * (1 + rng.choice([-1, 1]) * 0.4),
                 "C2": round(l["d"], 1), "C3": round(l["d"] * 0.98 + 0.02 * true_d, 1)}[kind]
            out.append({"obj": l["cls"], "d": round(d, 1), "o": l["hour"]})
        return json.dumps({"obstacles": out})

    for cond in ["C0", "C1", "C2", "C3"]:
        with open(f"{tmp}/outputs/qwen_{cond}.jsonl", "w") as f:
            for p in perc:
                S = p["lines_pred"] if cond in ("C2", "C3") else None
                lat = {"C0": 3.0, "C1": 3.4, "C2": 3.6, "C3": 3.6}[cond]
                f.write(json.dumps(dict(frame=p["frame"], text=answer(p, cond), latency_s=lat, S=S)) + "\n")


def test_analysis_end_to_end(tmp_path):
    fake_run(str(tmp_path))
    rep = analyse(str(tmp_path / "data"), str(tmp_path / "cache"), str(tmp_path / "outputs"),
                  str(tmp_path / "results"), backbones=("qwen",), n_boot=300)
    assert rep["validity"]["passed"]
    q = rep["qwen"]
    assert q["conditions"] == ["C0", "C1", "C2", "C3"]
    h = q["hypotheses"]
    assert h["H2_depth_text_worth_adding"]["passed"], h["H2_depth_text_worth_adding"]
    assert h["H3_copies_supplied_distances"]["passed"], h["H3_copies_supplied_distances"]
    assert q["table"]["C2"]["AbsRel"]["point"] < q["table"]["C1"]["AbsRel"]["point"] < q["table"]["C0"]["AbsRel"]["point"]
    # fake sensor lines equal ground truth; what is left is the 0.1 m rounding of the printed text
    assert 0 < rep["floor"]["median"] < 0.03
    sn = q["sensitivity"]
    assert set(sn["median_absrel"]) >= {"C0", "C1", "C2", "C3", "C4", "P"}
    assert sn["distance_aware_rel_reduction_C1_C2"]["lo"] <= sn["distance_aware_rel_reduction_C1_C2"]["hi"]
    assert sn["distance_aware"]["C2"]["AbsRel"] <= sn["distance_aware"]["C1"]["AbsRel"]
    for name in ["main_table.md", "main_table.tex", "report.json", "breakdowns_qwen.md", "sensitivity.md"]:
        assert (tmp_path / "results" / name).exists()
    print((tmp_path / "results" / "main_table.md").read_text())
