"""Diagnostic: how many saved answers fail to parse, and what do the failures look like? Read-only."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlmdist.parse import parse_answer
from vlmdist.prompts import PROMPTS

print("C1 prompt:", repr(PROMPTS["C1"][:400]))
for bb in ("smol", "qwen"):
    for c in ("C0", "C1", "C2", "C3", "C5"):
        p = f"outputs/{bb}_{c}.jsonl"
        if not os.path.exists(p):
            continue
        R = [json.loads(l) for l in open(p) if l.strip()]
        bad = [r for r in R if not parse_answer(r["text"])[1]]
        L = [len(r["text"]) for r in R]
        print(f"{bb} {c}: n={len(R)} unparsed={len(bad)} median_chars={sorted(L)[len(L)//2]} max_chars={max(L)} keys={sorted(R[0].keys())}")
R = [json.loads(l) for l in open("outputs/smol_C1.jsonl") if l.strip()]
bad = [r for r in R if not parse_answer(r["text"])[1]]
print("\n=== smol C1 failing examples:", len(bad))
for r in bad[:5]:
    print("HEAD:", repr(r["text"][:260]))
    print("TAIL:", repr(r["text"][-140:]), "\n")
ok = [r for r in R if parse_answer(r["text"])[1]]
print("=== smol C1 parsed example:", repr(ok[0]["text"][:260]) if ok else None)
