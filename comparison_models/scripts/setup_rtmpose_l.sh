#!/usr/bin/env bash
# Install the official recipe's photometric dependencies without changing RTMPose-M.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
sources="$root/.external_pose_sources"
base_python="${BIRD_HKE_BASE_PYTHON:-$(command -v python)}"
prefix="${RTMPOSE_L_ENV_PREFIX:-$sources/rtmpose-l-runtime}"

"$base_python" - <<'PY'
import torch, cv2, mmcv, mmengine, numpy
assert torch.__version__ == "2.7.0+cu128"
assert (mmcv.__version__, mmengine.__version__, numpy.__version__) == ("2.2.0", "0.10.7", "1.26.4")
PY

if [[ ! -f "$prefix/pyvenv.cfg" ]]; then
    [[ ! -e "$prefix" ]] || { echo "Choose a new RTMPOSE_L_ENV_PREFIX: $prefix" >&2; exit 1; }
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
assert Path(sys.base_prefix).resolve() == Path(base_prefix).resolve(), "RTMPose-L venv uses the wrong base"
PY
# The upstream recipe uses the Albumentations 1.x CoarseDropout schema.
# Keep the inherited numerical/OpenCV ABI when installing scikit-image.
"$python" -m pip install 'numpy==1.26.4' 'opencv-python-headless==4.11.0.86' \
    'albumentations==1.3.1' 'scikit-image==0.24.0' 'scikit-learn==1.5.2' 'qudida==0.0.4'
"$python" -c 'import albumentations, cv2, numpy, torch; assert albumentations.__version__ == "1.3.1" and cv2.__version__ == "4.11.0" and numpy.__version__ == "1.26.4"'
printf 'RTMPose-L interpreter %s\n' "$python"
