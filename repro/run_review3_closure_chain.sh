#!/usr/bin/env bash
set -euo pipefail
cd /data/experiment/de_conv_1
./venv2/bin/python - <<'PY'
import json
for path in ['results/smoke_optimizer_adam_smoke_v2.json',
             'results/smoke_optimizer_lbfgs_smoke_v3.json']:
    with open(path) as handle:
        result = json.load(handle)
    if not result.get('complete'):
        raise RuntimeError('Required optimizer smoke is incomplete: ' + path)
PY
./venv2/bin/python repro/sweep_ode_closure.py --out ode_closure.json > results/log_ode_closure.txt 2>&1
./venv2/bin/python repro/analyze_ode_closure.py > results/log_ode_closure_analysis.txt 2>&1
./venv2/bin/python repro/sweep_score_sde_ffhq.py --out score_sde_ffhq100.json > results/log_score_sde_ffhq100.txt 2>&1
./venv2/bin/python repro/analyze_score_sde_ffhq.py > results/log_score_sde_ffhq_analysis.txt 2>&1
./venv2/bin/python repro/sweep_optimizer_closure.py --mode adam --out optimizer_adam.json > results/log_optimizer_adam.txt 2>&1
./venv2/bin/python repro/sweep_optimizer_closure.py --mode lbfgs --out optimizer_lbfgs.json > results/log_optimizer_lbfgs.txt 2>&1
./venv2/bin/python repro/analyze_optimizer_closure.py > results/log_optimizer_closure_analysis.txt 2>&1
