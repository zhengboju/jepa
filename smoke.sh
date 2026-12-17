#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
import numpy as np, torch


assert torch.cuda.is_available() and torch.cuda.device_count() == 2, 'Expected exactly two visible CUDA devices.'
for i in range(2):
    dev=f'cuda:{i}'; m=torch.eye(8,dtype=torch.float64,device=dev); torch.linalg.cholesky(m); torch.cuda.synchronize(i)
    print(dev, torch.cuda.get_device_name(i), flush=True)

PY
bash prepare_data.sh
run=$(mktemp -d "$PWD/smoke.XXXXXX")
echo "Output: $run"
pids=(); trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done' EXIT
for i in 0 1; do
    if [[ $i = 0 ]]; then v=sadl; else v=no-supply; fi
    python -u train.py --device "cuda:$i" --data "${DATA:-data}" --out "$run/$v" --variant "$v" --seed 7 --steps 100 --batch 64 --width 16 > "$run/$v.log" 2>&1 &
    pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done; pids=()
for v in sadl no-supply; do echo "=== $v ==="; tail -n 10 "$run/$v.log"; done
((rc==0)) || exit 1
for v in sadl no-supply; do test -s "$run/$v/best.pt" && test -s "$run/$v/results.json" || exit 1; done
echo 'SMOKE_OK (two checkpoints; offline evaluation only)'
