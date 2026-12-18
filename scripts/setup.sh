#!/usr/bin/env bash
# One-time check of the GPUs, PyTorch, the Python packages and the preprocessed data, followed by the smoke test
# (python smoke_test.py). Install PyTorch with the CUDA build that matches the GPU and the driver first (see
# requirements.txt).
#
#   bash scripts/setup.sh
#
# Expected in data/processed (written by preprocess.py; its docstring and raw_paths describe the raw data it reads):
#   seed.npz, seed_meta.json, seed4.npz, seed4_meta.json      all models
#   raw_seed/, raw_seed4/                                     only the EEGNet baseline (preprocess.py --save_raw)
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== repository: $ROOT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
python - <<'EOF'
import sys
try:
    import torch
except ImportError:
    sys.exit('PyTorch is not installed: install the build that matches your GPU and driver first '
             '(see requirements.txt)')
print('python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA', torch.version.cuda,
      '| GPUs', torch.cuda.device_count())
if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) < (2, 4):
    sys.exit(f'PyTorch {torch.__version__} is older than 2.4 (requirements.txt), and pip would replace it with its '
             'default build: install a build of 2.4 or later that matches your GPU and driver first')
if not torch.cuda.is_available():
    sys.exit('CUDA is not available: check the driver (nvidia-smi) and install a CUDA build of PyTorch')
cap = 'sm_%d%d' % torch.cuda.get_device_capability(0)
print('GPU', torch.cuda.get_device_name(0), cap, '| torch built for', torch.cuda.get_arch_list())
if cap not in torch.cuda.get_arch_list():
    print(f'note: this PyTorch build lists no kernels for {cap}; the test below shows whether it runs anyway')
for i in range(torch.cuda.device_count()):
    try:
        x = torch.randn(256, 256, device=f'cuda:{i}')
        torch.nn.functional.conv1d(x[None], torch.randn(8, 256, 3, device=f'cuda:{i}'))   # real kernels
        (x @ x).sum().item()
    except RuntimeError as e:
        sys.exit(f'GPU {i}: {e}\nthis PyTorch build cannot run on this GPU: install a build for {cap} '
                 '(see requirements.txt)')
EOF
echo "CPU cores: $(nproc)   RAM: $(free -g | awk '/Mem/{print $2}') GB"

echo "== python packages"
python -m pip install -q -r requirements.txt

echo "== data in $ROOT/data/processed"
for f in seed.npz seed4.npz seed_meta.json seed4_meta.json; do
  if [ ! -f "data/processed/$f" ]; then
    echo "missing $ROOT/data/processed/$f: run preprocess.py first" \
         "(its docstring and raw_paths describe the expected raw data)"
    exit 1
  fi
done
if [ ! -d data/processed/raw_seed4 ] || [ ! -d data/processed/raw_seed ]; then
  echo "note: data/processed/raw_seed* not found (preprocess.py --save_raw) -> the EEGNet" \
       "baseline will fail, everything else works"
fi
python - "$ROOT/data/processed" <<'EOF'
import os
import sys

import numpy as np
for ds, n in [('seed', 30312), ('seed4', 37575)]:
    z = np.load(os.path.join(sys.argv[1], '%s.npz' % ds))
    assert len(z['label']) == n, f"{ds}.npz: {len(z['label'])} windows, expected {n}"
    print(ds, 'windows', len(z['label']), 'DE', z['de'].shape[1:], 'eye', z['eye'].shape[1])
EOF

echo "== smoke test (SEED-IV, fold 0, one epoch per run, one GPU)"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python smoke_test.py

echo
echo "== setup finished. Next, every experiment of the paper in the background (options: see scripts/run.sh):"
echo "   bash scripts/run.sh          # progress: tail -f logs/launch.log   status: bash scripts/status.sh"
