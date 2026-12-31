#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/mnt/d/NutriLens_Backend/venv_wsl/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_XET=1
export PY=$(ls ~/.local/share/uv/python/cpython-3.10.*/bin/python3.10 | head -1)
export SAM2_CHECKPOINT=/mnt/d/NutriLens_Backend/checkpoints/sam2.1_hiera_large.pt
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 METRIC3D_REPO=$HOME/.cache/torch/hub/yvanyin_metric3d_main
D=$HOME/nutri-run
export PYTHONPATH=$D/libs/utils-src:$D/MoGe:$PYTHONPATH
export HF_HUB_OFFLINE=1

"$PY" align_plate_pair.py
"$PY" capture_plate_pair.py
"$PY" measure_plate_pair.py "$@"
"$PY" score_plate_pair.py
