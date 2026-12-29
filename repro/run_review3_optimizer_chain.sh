#!/usr/bin/env bash
set -euo pipefail
cd /data/experiment/de_conv_1
./venv2/bin/python - <<'PY'
import json
for path in ['results/ode_closure_analysis.json', 'results/score_sde_ffhq100_analysis.json',
             'results/smoke_optimizer_adam_smoke_v2.json',
             'results/smoke_optimizer_lbfgs_smoke_v3.json']:
    with open(path) as handle:
        result = json.load(handle)
    if 'smoke_' in path and not result.get('complete'):
        raise RuntimeError('Required completed smoke: ' + path)
PY
./venv2/bin/python repro/sweep_optimizer_closure.py --mode adam --out optimizer_adam.json > results/log_optimizer_adam.txt 2>&1
./venv2/bin/python repro/sweep_optimizer_closure.py --mode lbfgs --out optimizer_lbfgs.json > results/log_optimizer_lbfgs.txt 2>&1
./venv2/bin/python repro/analyze_optimizer_closure.py > results/log_optimizer_closure_analysis.txt 2>&1
