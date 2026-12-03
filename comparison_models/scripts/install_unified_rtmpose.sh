#!/usr/bin/env bash
# Called by setup_linux_training_env.sh; builds against the selected Conda Python.
set -Eeuo pipefail
PREFIX="$1"
ROOT="$2"
CONDA="$3"
PY="$PREFIX/bin/python"
cd "$ROOT"
export PYTHONNOUSERSITE=1
bash "$ROOT/comparison_models/scripts/setup_external_pose_sources.sh"
"$PY" -m pip install -c "$ROOT/requirements.txt" -r "$ROOT/requirements-rtmpose.txt"
"$PY" -m pip install --no-build-isolation --no-deps 'chumpy==0.70'

# Reuse a working full MMCV, not mmcv-lite or a CPU-only build.
if "$PY" - <<'PY'
import torch, mmcv, mmcv._ext
from mmcv.ops import nms
assert mmcv.__version__ == "2.2.0"
assert torch.cuda.is_available()
boxes = torch.tensor([[0.,0.,20.,20.],[1.,1.,21.,21.]], device="cuda")
scores = torch.tensor([.9,.8], device="cuda")
assert len(nms(boxes, scores, .5)[1]) == 1
PY
then
    echo "Compatible compiled MMCV already installed; keeping it."
else
    if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        export TORCH_CUDA_ARCH_LIST="$("$PY" -c 'import torch; print(";".join(sorted({f"{a}.{b}" for a,b in (torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))})))')"
    fi
    [[ -n "$TORCH_CUDA_ARCH_LIST" ]] || { echo "No visible GPU: set TORCH_CUDA_ARCH_LIST." >&2; exit 1; }
    if [[ -z "${CUDA_HOME:-}" ]]; then
        if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
            export CUDA_HOME=/usr/local/cuda-12.8
        elif [[ -x "$PREFIX/bin/nvcc" ]]; then
            export CUDA_HOME="$PREFIX"
        else
            nvcc_path="$(command -v nvcc || true)"
            if [[ -n "$nvcc_path" ]]; then
                export CUDA_HOME="$(dirname "$(dirname "$(realpath "$nvcc_path")")")"
            fi
        fi
    fi
    if [[ ! -x "${CUDA_HOME:-/nonexistent}/bin/nvcc" ]] ||
       ! "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12.8,'; then
        # On WSL the Conda CUDA toolkit post-link can fail and roll back
        # environment metadata. Prefer the system WSL CUDA toolkit instead.
        if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
            echo "WSL: install the NVIDIA WSL CUDA 12.8 toolkit outside Conda (cuda-toolkit-12-8)." >&2
            echo "Do not install a Linux NVIDIA driver in WSL. Set CUDA_HOME=/usr/local/cuda-12.8 and retry." >&2
            exit 1
        fi
        echo "Installing the CUDA 12.8 compiler/toolkit into the selected Conda environment."
        "$CONDA" install --yes --prefix "$PREFIX" --freeze-installed -c nvidia 'cuda-toolkit=12.8'
        export CUDA_HOME="$PREFIX"
    fi
    "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12.8,' ||
        { echo "CUDA 12.8 compiler required for MMCV." >&2; exit 1; }
    command -v g++ >/dev/null || { echo "C++ compiler missing. On Ubuntu/WSL install build-essential." >&2; exit 1; }
    export PATH="$CUDA_HOME/bin:$PATH"
    export MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-2}"
    # Compile against the installed Torch 2.7/CUDA 12.8, never build-isolated torch.
    "$PY" -m pip install --no-build-isolation --no-deps --no-binary=mmcv \
        --no-cache-dir --force-reinstall 'mmcv==2.2.0'
fi

# Editable package supplies metadata. The CLI explicitly selects the pinned
# RTMPose-only overlay, avoiding the unrelated RTMO/MMDetection import.
if "$PY" - "$ROOT/.external_pose_sources/rtmpose" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import unquote, urlparse
import json
import sys
try:
    d = distribution("mmpose")
    info = json.loads(d.read_text("direct_url.json") or "{}")
    assert info.get("dir_info", {}).get("editable") is True
    assert Path(unquote(urlparse(info["url"]).path)).resolve() == Path(sys.argv[1]).resolve()
    assert d.version == "1.3.2"
except Exception:
    sys.exit(1)
PY
then
    echo "Pinned editable MMPose already installed; keeping it."
else
    "$PY" -m pip install --no-deps --no-build-isolation -e "$ROOT/.external_pose_sources/rtmpose"
fi
"$PY" "$ROOT/comparison_models/rtmpose/make_overlay.py"

# Register the local overlay in this Conda environment so normal Python
# inference imports also work, not only launcher subprocesses with PYTHONPATH.
"$PY" - "$ROOT" <<'PY'
import site
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
overlay = root / ".external_pose_sources/rtmpose_birdgaze_overlay"
assert (overlay / "mmpose/.mim/configs").is_dir(), (
    "Overlay configuration link is missing; rebuild the overlay locally, "
    "rather than copying the Titan absolute symlink."
)
site_dir = Path(site.getsitepackages()[0])
(site_dir / "bird_hke_rtmpose_overlay.pth").write_text(str(overlay) + "\n")
PY
env -u PYTHONPATH "$PY" - "$ROOT" <<'PY'
import sys
from pathlib import Path
import mmpose
from mmpose.models.heads import RTMCCHead
expected = Path(sys.argv[1]) / ".external_pose_sources/rtmpose_birdgaze_overlay/mmpose"
assert Path(mmpose.__file__).resolve().parent == expected.resolve(), mmpose.__file__
print("Normal Python imports the pinned RTMPose overlay: PASS")

# MMEngine resolves config scope metadata via installed distribution location,
# not necessarily via mmpose.__file__ (the overlay).
from mmengine.utils import get_installed_path
from mmengine.config import Config
upstream = Path(sys.argv[1]).resolve() / ".external_pose_sources/rtmpose"
mim = Path(get_installed_path("mmpose")) / ".mim"
for name in ("configs", "model-index.yml"):
    source = upstream / name
    target = mim / name
    if not source.exists():
        raise RuntimeError(f"Pinned MMPose metadata missing: {source}")
    if target.exists():
        if target.is_symlink() and target.resolve() != source.resolve():
            # Editable MMPose may use its own .mim links to the same pinned source.
            raise RuntimeError(f"Unexpected MMPose metadata symlink: {target}")
        if name == "configs" and not target.is_dir():
            raise RuntimeError(f"Expected metadata directory: {target}")
        if name == "model-index.yml" and (
            not target.is_file() or target.read_bytes() != source.read_bytes()
        ):
            raise RuntimeError(f"Unexpected MMPose metadata file: {target}")
        continue
    if target.is_symlink() or not mim.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Refusing to overwrite metadata or modify files outside the environment: {target}")
    mim.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    print(f"Registered MMPose metadata: {target}")
Config.fromfile(str(upstream / "projects/rtmpose/rtmpose/animal_2d_keypoint/rtmpose-m_8xb64-210e_ap10k-256x256.py"))
print("MMPose scoped configuration loading: PASS")
PY
