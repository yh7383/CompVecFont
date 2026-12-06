#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 required"'
python -c 'import torch, torchvision; print("Using torch",torch.__version__,"torchvision",torchvision.__version__)' || {
  echo 'Install matching PyTorch/torchvision first; see README.md.' >&2
  exit 1
}
python -m pip install -r requirements-runtime.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
