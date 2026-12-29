#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="vr301@172.16.65.85"
REMOTE="/data/experiment/de_conv_1"
SSH=(ssh -i "$HOME/.ssh/id_ed25519_srv" -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -p 3009 "$HOST")
SCP=(scp -i "$HOME/.ssh/id_ed25519_srv" -o ConnectTimeout=10 -P 3009)

retry() {
    while true; do
        set +e
        "$@"
        status=$?
        set -e
        if test "$status" = 0; then return 0; fi
        if test "$status" != 255; then return "$status"; fi
        sleep 30
    done
}

while true; do
    set +e
    "${SSH[@]}" "cd '$REMOTE' && test -f results/review2_chain.done && test ! -f results/review2_chain.failed"
    status=$?
    set -e
    if test "$status" = 0; then break; fi
    if test "$status" != 255; then exit "$status"; fi
    sleep 30
done

retry "${SSH[@]}" "cd '$REMOTE' && ./venv2/bin/python - <<'PY'
import json, os
for name in ('score_profile_generated.json', 'score_profile_real.json'):
    data = json.load(open('results/' + name))
    assert len(data['records']) == 4 and not data['cfg']['smoke']
law = json.load(open('results/law_stability.json'))
assert len(law['rows']) == 15 and all(len(row['operators']) == 20 for row in law['rows'])
assert not law['cfg']['smoke']
assert os.path.exists('results/law_stability_analysis.json')
PY"

cd "$ROOT"
retry "${SCP[@]}" \
    "$HOST:$REMOTE/results/score_profile_generated.json" \
    "$HOST:$REMOTE/results/score_profile_generated_x.pt" \
    "$HOST:$REMOTE/results/score_profile_real.json" \
    "$HOST:$REMOTE/results/score_profile_real_x.pt" \
    "$HOST:$REMOTE/results/law_stability.json" \
    "$HOST:$REMOTE/results/law_stability_analysis.json" \
    "$HOST:$REMOTE/results/log_score_profile_generated.txt" \
    "$HOST:$REMOTE/results/log_score_profile_real.txt" \
    "$HOST:$REMOTE/results/log_law_stability.txt" \
    "$HOST:$REMOTE/results/log_law_stability_analysis.txt" \
    "$ROOT/results/"
retry "${SSH[@]}" "cd '$REMOTE' && ./venv2/bin/python repro/analyze_score_profile.py > results/log_score_profile_analysis.txt 2>&1"
retry "${SCP[@]}" "$HOST:$REMOTE/results/score_profile_analysis.json" \
    "$HOST:$REMOTE/results/log_score_profile_analysis.txt" "$ROOT/results/"

retry "${SSH[@]}" "cd '$REMOTE'; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader; rm -f results/review2_rechecks.done results/review2_rechecks.failed; nohup bash -lc 'set -eE; trap \"touch $REMOTE/results/review2_rechecks.failed\" ERR; cd $REMOTE; ./venv2/bin/python repro/recheck_score_profile.py --source generated > results/log_score_profile_generated_recheck.txt 2>&1; ./venv2/bin/python repro/recheck_score_profile.py --source real > results/log_score_profile_real_recheck.txt 2>&1; ./venv2/bin/python repro/analyze_score_profile.py > results/log_score_profile_analysis.txt 2>&1; touch results/review2_rechecks.done' > results/log_review2_rechecks.txt 2>&1 & echo \$!"

while true; do
    set +e
    "${SSH[@]}" "if test -f '$REMOTE/results/review2_rechecks.failed'; then exit 2; elif test -f '$REMOTE/results/review2_rechecks.done'; then exit 0; else exit 3; fi"
    status=$?
    set -e
    if test "$status" = 0; then break; fi
    if test "$status" = 2; then exit 2; fi
    if test "$status" != 3 && test "$status" != 255; then exit "$status"; fi
    sleep 60
done

retry "${SCP[@]}" \
    "$HOST:$REMOTE/results/score_profile_generated_recheck.json" \
    "$HOST:$REMOTE/results/score_profile_real_recheck.json" \
    "$HOST:$REMOTE/results/log_score_profile_generated_recheck.txt" \
    "$HOST:$REMOTE/results/log_score_profile_real_recheck.txt" \
    "$HOST:$REMOTE/results/log_review2_rechecks.txt" \
    "$HOST:$REMOTE/results/score_profile_analysis.json" \
    "$HOST:$REMOTE/results/log_score_profile_analysis.txt" \
    "$ROOT/results/"
echo "Review2 formal results and Hutchinson rechecks synchronised."
