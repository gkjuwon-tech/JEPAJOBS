#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
jepa_python="${JEPA_PYTHON:-python}"
jepa_index="${JEPA_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
"$jepa_python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "JEPA-JOBS requires Python 3.12"'
"$jepa_python" -m pip install --index-url "$jepa_index" 'torch==2.10.0' 'torchvision==0.25.0'
"$jepa_python" -m pip install -r requirements.txt
if [[ "${JEPA_INSTALL_WANDB:-0}" == 1 ]]; then
    "$jepa_python" -m pip install 'wandb>=0.22,<1'
fi
"$jepa_python" -m pip check
"$jepa_python" -c 'import torch, transformers; print(f"PyTorch {torch.__version__}, CUDA usable={torch.cuda.is_available()}, Transformers {transformers.__version__}")'
