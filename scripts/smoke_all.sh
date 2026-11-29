#!/usr/bin/env bash
# Smoke test of every stage on 5 frames. Usage: bash scripts/smoke_all.sh   (run from the repo folder, venv active)
# Writes smoke.log. Smoke outputs go to files ending _smoke / adapters_smoke and are never read by analyze.py.
cd "$(dirname "$0")/.." || exit 1
: > smoke.log
step() { local name="$1"; shift; echo "=== $name" | tee -a smoke.log
  if "$@" >> smoke.log 2>&1; then echo "PASS  $name"; else echo "FAIL  $name   (see smoke.log)"; FAILED=1; fi; }
FAILED=0
step tests            python -m pytest tests -q
step perceive-train   python scripts/01_perceive.py --split train --smoke
step perceive-test    python scripts/01_perceive.py --split test --smoke
for B in smol qwen; do
  for C in C0 C1 C2 C5; do step "$B-$C" python scripts/02_run.py --backbone $B --cond $C --smoke; done
  step "$B-lora" python scripts/03_train_lora.py --backbone $B --smoke
  step "$B-C3"   python scripts/02_run.py --backbone $B --cond C3 --adapter adapters_smoke/$B --smoke
done
[ $FAILED = 0 ] && echo "ALL SMOKE STAGES PASSED" || echo "SOME STAGES FAILED: see the end of smoke.log"
