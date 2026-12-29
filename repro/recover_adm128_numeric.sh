#!/usr/bin/env bash
set -u
SSH=(ssh -i "$HOME/.ssh/id_ed25519_srv" -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -p 3009 vr301@172.16.65.85)
for ((i=0;i<180;i++)); do
  if "${SSH[@]}" 'cd /data/experiment/de_conv_1 && test -f results/adm128_numeric.json && grep -q '"'"'"sigma": 0.2'"'"' results/adm128_numeric.json' 2>/dev/null; then
    break
  fi
  "${SSH[@]}" 'cd /data/experiment/de_conv_1; if ! pgrep -f "^./venv2/bin/python repro/probe_adm128_numeric.py$" >/dev/null; then nohup ./venv2/bin/python repro/probe_adm128_numeric.py < /dev/null > results/log_adm128_numeric.txt 2>&1 & fi' 2>/dev/null || true
  sleep 60
done
"${SSH[@]}" 'cd /data/experiment/de_conv_1 && test -f results/adm128_numeric.json && grep -q '"'"'"sigma": 0.2'"'"' results/adm128_numeric.json' || exit 1
rsync -av -e 'ssh -i ~/.ssh/id_ed25519_srv -p 3009' 'vr301@172.16.65.85:/data/experiment/de_conv_1/results/{adm128_numeric.json,log_adm128_numeric.txt}' results/
