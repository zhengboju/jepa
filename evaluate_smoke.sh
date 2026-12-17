#!/usr/bin/env bash
# Resume evaluation only, using both saved smoke checkpoints and the original data.
set -euo pipefail
cd "$(dirname "$0")"
run=${1:?Usage: bash evaluate_smoke.sh smoke.XXXXXX}
data=${DATA:-data}
for f in "$run/sadl/best.pt" "$run/no-supply/best.pt" "$data/pusht.zip" "$data/split.json" "$data/images.npy" "$data/actions.npy" "$data/ends.npy"; do
  [[ -s $f ]] || { echo "Missing input: $f" >&2; exit 1; }
done
unset PYTHONPATH
export PYTHONNOUSERSITE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 CUDA_VISIBLE_DEVICES=''
py=.venv-rollout-headless/bin/python
if [[ ! -x $py ]] || ! "$py" headless_check.py; then bash setup_rollout.sh; fi
out=$(mktemp -d "$run/eval.XXXXXX"); echo "Results: $out"
"$py" -u check_expert.py --data "$data" --json "$out/expert_replay.json"
for v in sadl no-supply; do
  echo "=== $v closed loop ==="
  "$py" -u rollout.py --data "$data" --ckpt "$run/$v/best.pt" --json "$out/$v.json" --episodes 30 --budget 150 --first-seed 30000
done
