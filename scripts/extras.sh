#!/usr/bin/env bash
# Exploratory template-only extras (no VLM): cache perception under detector settings, then analyse on CPU.
#   setsid nohup bash scripts/extras.sh > logs/extras.out 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
source ../venv/bin/activate
mkdir -p logs
python scripts/05_extras_perceive.py --split val > logs/extras_val.log 2>&1
python scripts/05_extras_perceive.py --split test > logs/extras_test.log 2>&1
python scripts/06_extras_analyze.py > logs/extras_analyze.log 2>&1
echo EXTRAS_DONE
