#!/usr/bin/env bash
set -euo pipefail
cd /data/experiment/de_conv_1
while pgrep -f '^./venv2/bin/python repro/sweep_law_test.py .*review4_final_test.json$' >/dev/null; do sleep 60; done
./venv2/bin/python - <<'PY'
import json
with open('results/review4_final_analysis.json') as handle:
    json.load(handle)
PY
./venv2/bin/python repro/plot_review4_operators.py > results/log_review4_operators.txt 2>&1
./venv2/bin/python repro/sweep_review4_ncsn_scaling.py > results/log_review4_ncsn_scaling.txt 2>&1
./venv2/bin/python repro/analyze_review4_ncsn_scaling.py > results/log_review4_ncsn_scaling_analysis.txt 2>&1
