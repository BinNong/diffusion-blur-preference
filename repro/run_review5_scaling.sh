#!/usr/bin/env bash
set -Eeuo pipefail
cd /data/experiment/de_conv_1
trap 'echo "failed $(date -Is)" > results/review5_scaling.failed' ERR
./venv2/bin/python - <<'PY'
import hashlib,json,os
with open('results/review5_protocol_frozen.json') as handle:
    frozen=json.load(handle)
for path, expected in frozen['files_sha256'].items():
    if path not in {'repro/sweep_review5_scaling.py','repro/review5_operators.py'}:
        continue
    actual=hashlib.sha256(open(path,'rb').read()).hexdigest()
    if actual != expected:
        raise RuntimeError('Frozen protocol/hash mismatch: '+path)
print('Frozen protocol hashes verified',flush=True)
PY

gpu_ready() {
    for attempt in $(seq 1 30); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -le 2000 ] && ./venv2/bin/python -c 'import torch; assert torch.ones(1,device="cuda").sum().item()==1' >/dev/null 2>&1; then
            return 0
        fi
        echo "waiting for CUDA, attempt $attempt, memory used ${used} MiB"
        sleep 20
    done
    return 1
}

run_job() {
    local source=$1 suite=$2 output=$3 log=$4
    for attempt in $(seq 1 6); do
        gpu_ready
        echo "starting $output attempt $attempt at $(date -Is)"
        if ./venv2/bin/python repro/sweep_review5_scaling.py --source "$source" --suite "$suite" --out "$output" >> "$log" 2>&1; then
            return 0
        fi
        echo "resumable failure for $output attempt $attempt at $(date -Is)"
        sleep 60
    done
    return 1
}

run_job bsds real review5_bsds_scaling.json results/log_review5_bsds_scaling.txt
run_job cifar10 real review5_cifar10_scaling.json results/log_review5_cifar10_scaling.txt
run_job generated physical review5_physical_kernels.json results/log_review5_physical_kernels.txt
./venv2/bin/python - <<'PY'
import json
for name, expected in [('review5_bsds_scaling.json',6600),
                       ('review5_cifar10_scaling.json',6600),
                       ('review5_physical_kernels.json',5760)]:
    with open('results/'+name) as handle:
        raw=json.load(handle)
    if not raw.get('complete') or len(raw['rows']) != expected:
        raise RuntimeError('Incomplete review-5 raw output: '+name)
print('All review-5 raw measurements complete',flush=True)
PY
date -Is > results/review5_scaling.complete
