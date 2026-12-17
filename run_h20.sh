#!/usr/bin/env bash
# Two independent same-seed variants (NOT DDP, not the official four-task run).
set -euo pipefail
cd "$(dirname "$0")"
: "${DATA:=./data}" "${RUNS:=./gpu_runs}" "${STEPS:=8000}" "${BATCH:=128}" "${WIDTH:=32}" "${SEEDS:=7 19 31}"
read -r -a cards <<< "${CARDS:-0 1}"
if [[ -n ${CUDA_VISIBLE_DEVICES:-} && -z ${CARDS:-} ]]; then IFS=, read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"; fi
[[ ${#cards[@]} -eq 2 && ${cards[0]} != ${cards[1]} ]] || { echo 'Set CARDS="0 1" to two allocated device IDs.' >&2; exit 2; }
mkdir -p "$DATA" "$RUNS"
CUDA_VISIBLE_DEVICES="${cards[0]},${cards[1]}" python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==2; print([torch.cuda.get_device_name(i) for i in range(2)])'
DATA="$DATA" bash prepare_data.sh
pids=(); trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done' EXIT
run() {
  local variant="$1" card="$2" seed="$3" dir="$RUNS/${1}_${3}"
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES="$card" python -u train.py --device cuda --steps "$STEPS" --width "$WIDTH" --batch "$BATCH" --variant "$variant" --seed "$seed" --data "$DATA" --out "$dir" > "$dir/train.log" 2>&1 || return 1
  python -u rollout.py --ckpt "$dir/best.pt" --data "$DATA" --episodes 100 --json "$dir/rollout.json" >> "$dir/train.log" 2>&1
}
for seed in $SEEDS; do
  run sadl "${cards[0]}" "$seed" & pids=("$!")
  run no-supply "${cards[1]}" "$seed" & pids+=("$!")
  failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=1; done; pids=(); ((failed==0)) || exit 1
done
# Train direct imitation with identical budget on the same three seeds.
for seed in $SEEDS; do run bc "${cards[0]}" "$seed"; done
