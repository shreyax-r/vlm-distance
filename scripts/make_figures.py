"""Step 5. Figures for the paper, drawn from results/report.json only (so they come from the runs).

  python scripts/make_figures.py        # writes figs/fig_results.pdf
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--report", default="results/report.json")
ap.add_argument("--out", default="figs")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rep = json.load(open(a.report))
bbs = [b for b in ("qwen", "smol") if b in rep]
names = {"qwen": "Qwen2.5-VL-3B", "smol": "SmolVLM2-2.2B"}
colors = {"C0": "#8A94A6", "C1": "#B07AA1", "C2": "#2F6DB5", "C3": "#E08A1E", "C4": "#3E9B5F", "C4s": "#1B5E3A", "C5": "#5BA4CF", "P": "#C8C8C8"}

fig, axes = plt.subplots(1, 1 + len(bbs), figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=[1.5] + [1] * len(bbs)))
ax = axes[0]
order = ["P", "C0", "C1", "C2", "C3", "C4", "C4s", "C5"]
x = 0
ticks, labels = [], []
for bb in bbs:
    t = rep[bb]["table"]
    for c in [c for c in order if c in t]:
        m = t[c]["AbsRel"]
        ax.errorbar(x, m["point"], yerr=[[m["point"] - m["lo"]], [m["hi"] - m["point"]]], fmt="o", ms=3.5, capsize=2,
                    color=colors[c], lw=1)
        ticks.append(x)
        labels.append(c)
        x += 1
    ax.text(x - (len([c for c in order if c in t]) + 1) / 2, 0.02, names[bb], ha="center", va="bottom", fontsize=6.5, transform=ax.get_xaxis_transform())
    x += 1
ax.set_yscale("log")
ax.set_xticks(ticks), ax.set_xticklabels(labels, fontsize=5.5)
ax.set_ylabel("AbsRel (95% CI, log scale)", fontsize=7), ax.tick_params(axis="y", labelsize=6.5)
ax.set_title("(a) distance error by condition", fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)

for ax, bb in zip(axes[1:], bbs):
    bands = ["0.5-2 m", "2-4 m", "4-6 m"]
    bd = rep[bb]["breakdown"]["range band"]
    for c in [c for c in ["C1", "C2", "C3", "C4"] if c in bd[bands[0]]]:
        ax.plot(range(3), [bd[b][c]["AbsRel"] for b in bands], "o-", ms=3, lw=1.1, color=colors[c], label=c)
    ax.set_yscale("log")
    ax.set_xticks(range(3)), ax.set_xticklabels(bands, fontsize=6.5), ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title(f"({'bc'[bbs.index(bb)]}) {names[bb]} by range", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig_results.pdf"))
print("wrote", os.path.join(a.out, "fig_results.pdf"))
