"""Writes paper/supp_prompts.tex from the prompts in vlmdist/prompts.py, so the supplementary cannot drift from the code."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlmdist.prompts import PROMPTS

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper")
os.makedirs(PAPER, exist_ok=True)

out = []
for c in ["C0", "C1", "C2"]:
    out.append(f"\\textbf{{{c}}}" + (" (also used for C3 and C5)" if c == "C2" else "") + "\n\\begin{quote}\\scriptsize\\begin{verbatim}")
    text = PROMPTS[c]
    out.append("\n".join(__import__("textwrap").wrap(text, 52, replace_whitespace=False)) if "\n" not in text else
               "\n".join(l for part in text.split("\n") for l in (__import__("textwrap").wrap(part, 52) or [""])))
    out.append("\\end{verbatim}\n\\end{quote}")
open(os.path.join(PAPER, "supp_prompts.tex"), "w").write("\n".join(out) + "\n")
print("wrote paper/supp_prompts.tex")
