#!/usr/bin/env bash
# Matched-budget confirmation: same batches, width, LR and image goals within each seed.
set -euo pipefail
cd "$(dirname "$0")"
py=.venv-rollout-headless/bin/python
[[ -x $py ]] || { echo 'Run bash setup_rollout.sh first' >&2; exit 1; }
data=${DATA:-data}; steps=${STEPS:-1000}
"$py" -c 'import torch; assert torch.cuda.device_count()==2 and torch.cuda.is_available(), "Expected two visible CUDA devices"'
mkdir -p runs; root=$(mktemp -d runs/paired-confirm.XXXXXX); echo "Output: $root"
pids=(); trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || :; done' EXIT
for seed in ${SEEDS:-7 19 31}; do
  dir="$root/seed$seed"; mkdir "$dir"
  for i in 0 1; do
    if [[ $i = 0 ]]; then v=sadl; else v=no-supply; fi
    "$py" -u train.py --device "cuda:$i" --seed "$seed" --steps "$steps" --width 16 --batch 64 --variant "$v" --data "$data" --out "$dir/$v" > "$dir/$v.log" 2>&1 & pids+=("$!")
  done
  failed=0; for p in "${pids[@]}"; do wait "$p" || failed=1; done; pids=()
  if ((failed)); then tail -n 20 "$dir"/*.log; exit 1; fi
  for ck in last best; do
    "$py" -u eval_matched.py --run "$dir" --data "$data" --split val --checkpoint "$ck" --json "$dir/$ck.json" > "$dir/$ck.eval.log"
  done
  "$py" - "$dir" <<'PY'
import sys,json,statistics as st
from pathlib import Path
p=Path(sys.argv[1]); print(p)
for mode in ('last','best'):
    j=json.loads((p/(mode+'.json')).read_text()); s=j['summary']; a='sadl'; b='no-supply'; diffs=[100*(r['scores'][a]['final']-r['scores'][b]['final']) for r in j['rows']]
    print(f"{mode} steps={s['steps']} final_delta_pp={st.mean(diffs):+.2f} median_pp={st.median(diffs):+.2f} W/T/L={sum(d>1e-4 for d in diffs)}/{sum(abs(d)<=1e-4 for d in diffs)}/{sum(d< -1e-4 for d in diffs)}")
PY
done
