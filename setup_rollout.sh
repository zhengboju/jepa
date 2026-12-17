#!/usr/bin/env bash
# Create a separate rollout venv. All installs go to this venv; reuse torch/numpy.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
base=$(python -c 'import sys; print(sys._base_executable)')
venv=.venv-rollout-headless
if [[ ! -e $venv ]]; then "$base" -m venv --system-site-packages "$venv"; fi
py="$venv/bin/python"
"$py" -c 'import sys,torch,numpy; assert sys.prefix != sys.base_prefix; print("Using base runtime:", torch.__version__, numpy.__version__)'
# Force a local copy even if the global cv2 distribution is newer or claims the
# same name/version. Do not remove a global package or resolve a new NumPy.
"$py" -m pip install --no-deps --ignore-installed 'opencv-python-headless==4.10.0.84'
# Resolve simulator dependencies normally, with the already-working numpy held fixed.
nv=$("$py" -c 'import numpy; print(numpy.__version__)')
"$py" -m pip install "numpy==$nv" -r requirements.txt
# This one wheel declares GUI opencv-python by distribution name. Its cv2 API is
# provided above; resolving its dependencies again would fetch the GUI build.
"$py" -m pip install --no-deps 'gym-pusht==0.1.5'
"$py" headless_check.py
