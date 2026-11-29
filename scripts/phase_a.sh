#!/usr/bin/env bash
# Phase A: perception caches and validation runs for prompt freezing. Launch detached:
#   setsid nohup bash scripts/phase_a.sh > logs/phase_a.out 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
source ../venv/bin/activate
mkdir -p logs
python scripts/01_perceive.py --split val --n 100 > logs/perc_val.log 2>&1 || { echo "FAILED perc_val"; exit 1; }
( python scripts/01_perceive.py --split train --n 2000 > logs/perc_train.log 2>&1 && \
  python scripts/01_perceive.py --split test --n 1000 > logs/perc_test.log 2>&1 ) &
for B in smol qwen; do
  ( for C in C0 C1 C2; do python scripts/02_run.py --backbone $B --cond $C --split val --n 100 > logs/val_${B}_${C}.log 2>&1; done ) &
done
wait
echo PHASE_A_DONE
