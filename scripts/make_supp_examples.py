"""Writes paper/supp_examples.tex from results/info.json (written by scripts/collect_info.py), so the supplementary
examples come straight from the raw outputs.   python scripts/make_supp_examples.py"""
import json
import os


def esc(t):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("{", r"\{"), ("}", r"\}")):
        t = t.replace(a, b)
    return t


def short(fid):
    p = fid.split("/")
    return esc(p[0] + "/.../" + p[-1][-36:])


def lst(items, kind, limit=6):
    if not items:
        return "(empty list)"
    s = ", ".join(f"{esc(c)} {d:g}\\,m" + (f" @{t:+.0f}$^\\circ$" if kind == "p" else "") for c, d, t in items[:limit])
    return s + (f" ... ({len(items) - limit} more)" if len(items) > limit else "")


info = json.load(open("results/info.json"))
names = {"qwen": "Qwen2.5-VL-3B", "smol": "SmolVLM2-2.2B"}
out = [r"\paragraph{Selection rule.} Three frames are the first frame of each of the first three scenes of a seed-0 permutation of the "
       f"{info['n_frames']}-frame evaluation set, chosen before any output was read; the fourth is the evaluated frame with the highest mean relative "
       r"distance error of Qwen2.5-VL-3B C2 among frames with at least two matched objects, shown as a failure case. Text only (no image is shown). "
       r"Distances in metres, bearings in degrees (positive to the right); $S$ is the text supplied in C1 (without distances) and C2."]
for k, e in enumerate(info["examples"], 1):
    title = f"Example {k} ({'failure case' if e['kind'] == 'failure' else 'rule-selected'}): " + short(e["frame"])
    out.append(r"\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.05}")
    out.append(r"\begin{tabular}{@{}p{0.1\textwidth}p{0.86\textwidth}@{}}\toprule")
    out.append(r"\multicolumn{2}{@{}l}{\textbf{" + title + r"}}\\\midrule")
    out.append(r"ground truth & " + lst([tuple(g) for g in e["gt"]], "p") + r" \\")
    s = e["runs"].get("qwen_C2", {}).get("S")
    if s:
        out.append(r"supplied $S$ (C2) & " + ", ".join(f"{esc(c)} {d:g}\\,m {h} o'clock" for c, d, h in s) + r" \\")
    out.append(r"\midrule")
    for b in ("qwen", "smol"):
        for c in ("C0", "C1", "C2", "C3"):
            r = e["runs"].get(f"{b}_{c}")
            if r:
                out.append(f"{names[b]} {c} & " + lst([tuple(x) for x in r["parsed"]], "p") + r" \\")
    out.append(r"\bottomrule\end{tabular}\end{table*}")
(os.makedirs("paper", exist_ok=True) or open("paper/supp_examples.tex", "w")).write("\n".join(out) + "\n")
print("wrote paper/supp_examples.tex")
