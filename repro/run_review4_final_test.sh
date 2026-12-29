#!/usr/bin/env bash
set -euo pipefail
cd /data/experiment/de_conv_1
./venv2/bin/python repro/sweep_law_test.py --nimg 120 --families R4C R4E R4G R4S --out review4_final_test.json > results/log_review4_final_test.txt 2>&1
./venv2/bin/python repro/analyze_review4_final.py > results/log_review4_final_analysis.txt 2>&1
