#!/usr/bin/env bash
# Build the original HRVMamba kernels in a child environment of the verified RTMPose runtime.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
sources="$root/.external_pose_sources"
base_python="${BIRD_HKE_BASE_PYTHON:-$(command -v python)}"
prefix="${HRVMAMBA_ENV_PREFIX:-$sources/hrvmamba-runtime}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export MAX_JOBS="${MAX_JOBS:-2}"
export PATH="$CUDA_HOME/bin:$PATH"

pin() {
    local url="$1" dir="$2" revision="$3"
    if [[ ! -d "$dir/.git" ]]; then
        git clone --no-checkout "$url" "$dir"
        git -C "$dir" checkout --detach "$revision"
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$revision" ]] ||
        { echo "Unexpected upstream revision at $dir" >&2; exit 1; }
}

mkdir -p "$sources"
pin https://github.com/zhanghao5201/HRVMamba.git "$sources/hrvmamba" 7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2
pin https://github.com/MzeroMiko/VMamba.git "$sources/vmamba-scan" 2ed52ead062a51a64521ed3871d52914bf532876

"$base_python" - <<'PY'
import torch, mmcv, mmengine, triton, fvcore, timm, einops
assert torch.__version__ == "2.7.0+cu128" and torch.cuda.is_available(), torch.__version__
assert torch.cuda.get_device_capability()[0] >= 8
assert mmcv.__version__ == "2.2.0" and mmengine.__version__ == "0.10.7"
PY
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "CUDA 12.8 nvcc required at $CUDA_HOME/bin/nvcc" >&2; exit 1; }

if [[ ! -f "$prefix/pyvenv.cfg" ]]; then
    [[ ! -e "$prefix" ]] || { echo "Choose a new HRVMAMBA_ENV_PREFIX: $prefix" >&2; exit 1; }
    "$base_python" -m venv --system-site-packages "$prefix"
fi
python="$prefix/bin/python"
"$python" - "$prefix" "$base_python" <<'PY'
from pathlib import Path
import subprocess
import sys
prefix, base = sys.argv[1:]
assert Path(sys.prefix).resolve() == Path(prefix).resolve()
base_prefix = subprocess.check_output([base, '-c', 'import sys; print(sys.prefix)'], text=True).strip()
assert Path(sys.base_prefix).resolve() == Path(base_prefix).resolve(), "HRVMamba venv uses the wrong base"
PY

# Use committed source rather than the prebuilt legacy Linux libraries in the HRVMamba repository.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/birdhke-hrvmamba.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/dcn" "$scratch/scan"
git -C "$sources/hrvmamba" archive HEAD:pose_estimation/DCNv4_op setup.py src DCNv4 |
    tar -xf - -C "$scratch/dcn"
git -C "$sources/vmamba-scan" archive HEAD:kernels/selective_scan setup.py csrc |
    tar -xf - -C "$scratch/scan"
"$python" "$root/comparison_models/hrvmamba/prepare_dcnv4.py" "$scratch/dcn/DCNv4"
"$python" -m pip install --no-build-isolation --no-deps "$scratch/dcn" "$scratch/scan"
"$python" - <<'PY'
import torch
from DCNv4 import DCNv4
import selective_scan_cuda_oflex
assert callable(DCNv4) and callable(selective_scan_cuda_oflex.fwd) and callable(selective_scan_cuda_oflex.bwd)
print("Pinned HRVMamba CUDA extensions imported:", torch.cuda.get_device_name())
PY
printf 'HRVMamba interpreter %s\n' "$python"
