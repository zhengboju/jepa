#!/usr/bin/env bash
# Training reads data with torch/numpy only. Optional decoders live in a local venv.
set -euo pipefail
cd "$(dirname "$0")"
data=${DATA:-data}
if python - "$data" <<'PY'
from pathlib import Path
import json, sys, numpy as np
p=Path(sys.argv[1])
try:
    im=np.load(p/'images.npy',mmap_mode='r'); ac=np.load(p/'actions.npy',mmap_mode='r'); ends=np.load(p/'ends.npy'); sp=json.loads((p/'split.json').read_text())
    assert im.shape==(25650,3,48,48) and im.dtype==np.uint8 and ac.shape==(25650,2) and len(ends)==206 and ends[-1]==len(im)
    assert sorted(sum(sp.values(),[]))==list(range(len(ends))) and [len(sp[k]) for k in ('train','val','test')]==[164,21,21]
except (OSError,ValueError,AssertionError,KeyError): sys.exit(1)
print('Reusing prepared Push-T data:',p)
PY
then exit 0; fi
py=python
if ! "$py" -c 'import cv2; from numcodecs import blosc' 2>/dev/null; then
  venv=${PREP_VENV:-.venv-prepare}; python -m venv --system-site-packages "$venv"; py="$venv/bin/python"
  "$py" -m pip install -r requirements-prepare.txt
fi
"$py" prepare.py --dir "$data"
