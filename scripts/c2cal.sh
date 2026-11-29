#!/usr/bin/env bash
# Exploratory C2cal (calibrated supplied distances) for both backbones, then the CPU analysis.
# The factor 0.7293086 is the value used for the reported C2cal runs (refitting today gives 0.7298, see results/extras.json).
#   setsid nohup bash scripts/c2cal.sh 1000 > logs/c2cal.out 2>&1 < /dev/null &
N="${1:-1000}"
cd "$(dirname "$0")/.." || exit 1
source ../venv/bin/activate
mkdir -p logs
for B in smol qwen; do
  python scripts/02_run.py --backbone $B --cond C2cal --scale 0.7293086 --n "$N" > logs/${B}_C2cal.log 2>&1 &
done
wait
python scripts/07_c2cal_analyze.py > logs/c2cal_analyze.log 2>&1
echo C2CAL_DONE
