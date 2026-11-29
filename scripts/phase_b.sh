#!/usr/bin/env bash
# Phase B (after prompts are frozen): test runs, LoRA, C3 for both backbones in parallel; then latency alone; then analysis.
#   setsid nohup bash scripts/phase_b.sh 1000 > logs/phase_b.out 2>&1 < /dev/null &
N="${1:-1000}"
cd "$(dirname "$0")/.." || exit 1
source ../venv/bin/activate
mkdir -p logs
for B in smol qwen; do
  ( for C in C0 C1 C2 C5; do python scripts/02_run.py --backbone $B --cond $C --n "$N" > logs/${B}_${C}.log 2>&1; done
    python scripts/03_train_lora.py --backbone $B > logs/${B}_lora.log 2>&1
    python scripts/02_run.py --backbone $B --cond C3 --adapter adapters/$B --n "$N" > logs/${B}_C3.log 2>&1 ) &
done
wait
python scripts/04_latency.py --n 100 > logs/latency.log 2>&1
python scripts/analyze.py > logs/analyze.log 2>&1 && python scripts/make_figures.py >> logs/analyze.log 2>&1
echo PHASE_B_DONE
