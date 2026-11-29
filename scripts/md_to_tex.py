"""Turns the markdown result files written by the analysis scripts into LaTeX for the supplementary PDF.
  python scripts/md_to_tex.py            # results/*.md -> results/*.tex (pipe tables become tabulars)
"""
import glob
import re


def esc(t):
    t = t.replace("\\", "\\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        t = t.replace(a, b)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    return t.replace("~", r"\textasciitilde{}").replace(" -", " $-$") if False else t


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [c for i, c in enumerate(cells) if not (i == 1 and all(set(x) <= set("-: ") for x in c))]
    n = len(cells[0])
    wide = n >= 7                       # wide tables span both columns
    out = [(r"\begin{table*}[t]\centering\resizebox{0.95\textwidth}{!}{" if wide else r"\begin{center}\resizebox{\columnwidth}{!}{") + r"\begin{tabular}{@{}l" + "r" * (n - 1) + r"@{}}", r"\toprule"]
    for i, c in enumerate(cells):
        out.append(" & ".join(esc(x).replace(" / ", r" / ") for x in c) + r" \\")
        if i == 0:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}}" + (r"\end{table*}" if wide else r"\end{center}")]
    return "\n".join(out)


def convert(md):
    md = md.replace("|G|", "G")
    out, block = [], []
    def flush():
        if block:
            out.append(table(block)); block.clear()
    for line in md.split("\n"):
        if line.startswith("|"):
            block.append(line); continue
        flush()
        if line.startswith("### "):
            out.append(r"\paragraph{" + esc(line[4:]) + "}")
        elif line.startswith("## "):
            out.append(r"\subsection*{" + esc(line[3:]) + "}")
        elif line.startswith("# "):
            continue
        elif line.strip():
            out.append(esc(line) + "\n")
    flush()
    return "\n".join(out)


if __name__ == "__main__":
    for p in glob.glob("results/*.md"):
        open(p[:-3] + ".tex" if not p.endswith("main_table.md") else "results/main_table_md.tex", "w").write(convert(open(p).read()))
        print("wrote", p)
