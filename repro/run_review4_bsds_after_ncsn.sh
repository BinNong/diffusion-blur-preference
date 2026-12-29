#!/usr/bin/env bash
set -euo pipefail
cd /data/experiment/de_conv_1
for ((i=0;i<43200;i++)); do
    if test -f results/review4_ncsn_scaling_analysis.json; then break; fi
    sleep 60
done
./venv2/bin/python - <<'PY'
import json
with open('results/review4_ncsn_scaling_analysis.json') as handle:
    json.load(handle)
PY
./venv2/bin/python repro/sweep_review4_bsds_probes.py > results/log_review4_bsds_probes.txt 2>&1
./venv2/bin/python repro/analyze_review4_bsds_probes.py > results/log_review4_bsds_probes_analysis.txt 2>&1
