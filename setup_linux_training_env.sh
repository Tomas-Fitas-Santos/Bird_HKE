#!/usr/bin/env bash
# Install or repair Bird_HKE's shared Linux/WSL Conda environment.
# Run from the repository root. Existing compatible packages are reused; training files are never changed.
set -Eeuo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

mode="${1:-install}"
case "$mode" in
    install|--verify|--verify-gpu) ;;
    *) die "Usage: bash setup_linux_training_env.sh [--verify | --verify-gpu]" ;;
esac
[[ $# -le 1 ]] || die 'Only one mode argument is accepted.'

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] ||
    die 'The pinned CUDA wheels require Linux x86_64.'

repo_root="$(realpath "${BIRD_HKE_REPO:-$PWD}")"
[[ -f "$repo_root/requirements.txt" && -f "$repo_root/Bird_HKE/tools/train.py" ]] ||
    die 'Run from the Bird_HKE repository root, or set BIRD_HKE_REPO to it.'

env_name="${BIRD_HKE_ENV_NAME:-bird_hke-cu128}"
env_prefix="${BIRD_HKE_ENV_PREFIX:-}"
[[ "$env_name" =~ ^[a-zA-Z0-9._-]+$ && "$env_name" != base ]] || die "Choose a non-base Conda environment name."

export PYTHONNOUSERSITE=1
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    conda_bin="$CONDA_EXE"
elif command -v conda >/dev/null 2>&1; then
    conda_bin=conda
elif [[ -x "$HOME/miniconda3/bin/conda" ]]; then
    conda_bin="$HOME/miniconda3/bin/conda"
elif [[ -x "$HOME/miniforge3/bin/conda" ]]; then
    conda_bin="$HOME/miniforge3/bin/conda"
else
    die 'Conda was not found. Install Miniconda/Miniforge under your account, or set CONDA_EXE.'
fi

if [[ -z "$env_prefix" ]]; then
    find_named_env() {
        "$conda_bin" env list --json | python3 -c '
import json, sys
from pathlib import Path
matches = [p for p in json.load(sys.stdin)["envs"] if Path(p).name == sys.argv[1]]
if len(matches) > 1:
    sys.exit("Duplicate environment name; specify BIRD_HKE_ENV_PREFIX.")
print(matches[0] if matches else "")
' "$env_name"
    }
    env_prefix="$(find_named_env)"
    if [[ -z "$env_prefix" ]]; then
        [[ "$mode" == install ]] || die "Environment not found: $env_name"
        "$conda_bin" create --yes --name "$env_name" python=3.10 pip
        env_prefix="$(find_named_env)"
        [[ -n "$env_prefix" ]] || die "Created environment not found"
    fi
fi
[[ "$env_prefix" = /* && "$env_prefix" != / && "$env_prefix" != "$HOME" ]] ||
    die 'Choose a dedicated absolute environment prefix.'
base_prefix="$("$conda_bin" info --base)"
[[ "$(realpath -m "$env_prefix")" != "$(realpath -m "$base_prefix")" ]] || die "Do not modify Conda base."

env_python() { "$env_prefix/bin/python" "$@"; }
rtmpose_verify() {
    PYTHONPATH="$repo_root/.external_pose_sources/rtmpose_birdgaze_overlay:$repo_root:$repo_root/.external_pose_sources/rtmpose" \
        env_python "$repo_root/comparison_models/scripts/verify_unified_runtime.py" "$@"
}

verify_packages() {
    env_python - "$repo_root" <<'PY'
import importlib.metadata as metadata
import pathlib
import sys

import cv2
import numpy
import torch
import torchvision
import yacs
import causal_conv1d_cuda
import selective_scan_cuda
from mamba_ssm import Mamba

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "MambaVision"))
from mambavision.models.mamba_vision import MambaVision

assert torch.__version__ == "2.7.0+cu128", torch.__version__
assert torchvision.__version__ == "0.22.0+cu128", torchvision.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert metadata.version("mamba-ssm").startswith("2.2.6.post3"), metadata.version("mamba-ssm")
assert metadata.version("causal-conv1d").startswith("1.5.3.post1"), metadata.version("causal-conv1d")
print("Package/import verification: PASS")
print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("Mamba:", metadata.version("mamba-ssm"), "Causal Conv1d:", metadata.version("causal-conv1d"))
PY
    rtmpose_verify
    env_python -m pip check
}

verify_gpu() {
    env_python - <<'PY'
import torch
from mamba_ssm import Mamba

assert torch.cuda.is_available(), "No CUDA GPU is visible. Run this check in a GPU allocation."
model = Mamba(d_model=16, d_state=16, d_conv=4, expand=2).cuda()
x = torch.randn(1, 8, 16, device="cuda", requires_grad=True)
model(x).square().mean().backward()
torch.cuda.synchronize()
assert x.grad is not None and torch.isfinite(x.grad).all()
print("Mamba CUDA forward/backward: PASS on", torch.cuda.get_device_name(0))
PY
}

if [[ "$mode" == --verify || "$mode" == --verify-gpu ]]; then
    [[ -x "$env_prefix/bin/python" ]] || die "Environment not found: $env_prefix"
    verify_packages
    if [[ "$mode" == --verify-gpu ]]; then verify_gpu; rtmpose_verify --gpu; fi
    exit 0
fi

if [[ -e "$env_prefix" ]]; then
    [[ -d "$env_prefix/conda-meta" && -x "$env_prefix/bin/python" ]] ||
        die "Existing path is not a Conda Python environment: $env_prefix"
    printf 'Reusing existing Conda environment: %s\n' "$env_prefix"
else
    mkdir -p "$(dirname "$env_prefix")"
    "$conda_bin" create --yes --prefix "$env_prefix" python=3.10 pip
fi
env_python "$repo_root/comparison_models/scripts/check_unified_install.py"
export PATH="$env_prefix/bin:$PATH"
rm -f "$env_prefix/bird_hke_unified_env.json"
touch "$env_prefix/.bird_hke_install_in_progress"
printf 'Installing PyTorch 2.7.0 with CUDA 12.8 in %s\n' "$env_prefix"
env_python -m pip install 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128' \
    'torchaudio==2.7.0+cu128' --index-url https://download.pytorch.org/whl/cu128

# requirements.txt pins the rest of the project and the same PyTorch wheels.
env_python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r "$repo_root/requirements.txt"
env_python -m pip install 'packaging==25.0' 'ninja==1.11.1.4'

# These releases provide matching CUDA 12 / torch 2.7 / CPython 3.10 wheels.
# Match the PyTorch C++ ABI; selecting the wrong ABI fails at import/runtime.
abi="$(env_python -c \
    'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')"
abi="${abi//$'\r'/}"
abi="${abi//$'\n'/}"
[[ "$abi" == TRUE || "$abi" == FALSE ]] || die "Could not determine PyTorch C++ ABI: $abi"

if [[ "$abi" == FALSE ]]; then
    conv_sha=1f245d0fc9eeb83ecdad26400cf157cca357860462190bd66fde14a58229f1f0
    mamba_sha=059f3740d811a80c1bb09ae6af0f72f0ba19a28ef641b4fa36606643cc593c7d
else
    conv_sha=3a60ede12aa2bcd0e0cd435956bb65a9d85260381c9d99ea4c45551e3174b894
    mamba_sha=8e19f1dd75b67c6f65433b5a02a009ceab03166430b16c7983873b7f160c3056
fi

conv_name="causal_conv1d-1.5.3.post1+cu12torch2.7cxx11abi${abi}-cp310-cp310-linux_x86_64.whl"
mamba_name="mamba_ssm-2.2.6.post3+cu12torch2.7cxx11abi${abi}-cp310-cp310-linux_x86_64.whl"
if [[ -n "${BIRD_HKE_WHEEL_DIR:-}" ]]; then
    [[ -f "$BIRD_HKE_WHEEL_DIR/$conv_name" && -f "$BIRD_HKE_WHEEL_DIR/$mamba_name" ]] ||
        die "Missing matching CUDA wheels in BIRD_HKE_WHEEL_DIR=$BIRD_HKE_WHEEL_DIR"
    printf '%s  %s\n' "$conv_sha" "$BIRD_HKE_WHEEL_DIR/$conv_name" | sha256sum --check --status ||
        die 'The local causal-conv1d wheel has an unexpected SHA-256.'
    printf '%s  %s\n' "$mamba_sha" "$BIRD_HKE_WHEEL_DIR/$mamba_name" | sha256sum --check --status ||
        die 'The local mamba-ssm wheel has an unexpected SHA-256.'
    conv_source="$BIRD_HKE_WHEEL_DIR/$conv_name"
    mamba_source="$BIRD_HKE_WHEEL_DIR/$mamba_name"
else
    conv_source="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.3.post1/${conv_name/+/%2B}#sha256=$conv_sha"
    mamba_source="https://github.com/state-spaces/mamba/releases/download/v2.2.6.post3/${mamba_name/+/%2B}#sha256=$mamba_sha"
fi

if env_python -c 'import importlib.metadata as m; import torch; import causal_conv1d_cuda, selective_scan_cuda; from mamba_ssm import Mamba; assert m.version("mamba-ssm").startswith("2.2.6.post3"); assert m.version("causal-conv1d").startswith("1.5.3.post1")'; then
    echo "Compatible Mamba CUDA extensions already installed; keeping them."
else
    env_python -m pip install --no-deps --force-reinstall "$conv_source" "$mamba_source"
fi

# MMPose and the local MMCV extension use this same Python executable.
bash "$repo_root/comparison_models/scripts/install_unified_rtmpose.sh" "$env_prefix" "$repo_root" "$conda_bin"
verify_packages
verify_gpu
rtmpose_verify --gpu
env_python - "$env_prefix" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1], "bird_hke_unified_env.json").write_text(json.dumps({
    "schema": 1, "profile": "bird_hke_all_models", "python": "3.10",
    "torch": "2.7.0+cu128", "numpy": "1.26.4", "mmcv": "2.2.0"
}, indent=2) + "\n")
PY

# Keep a package inventory outside the Git working tree for reporting.
env_python -m pip freeze > "$env_prefix/bird_hke_pip_freeze.txt"
"$conda_bin" list -p "$env_prefix" --explicit > "$env_prefix/bird_hke_conda_explicit.txt"
rm "$env_prefix/.bird_hke_install_in_progress"
printf '\nEnvironment ready: %s\n' "$env_prefix"
printf 'Repeat with the same environment name/prefix and --verify-gpu for a read-only runtime check.\n'
printf 'To activate in an interactive shell: conda activate "%s"\n' "$env_prefix"
printf 'Then run the training protocol audit and a smoke test for each model.\n'
