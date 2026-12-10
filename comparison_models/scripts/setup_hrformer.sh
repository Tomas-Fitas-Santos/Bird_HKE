#!/usr/bin/env bash
# HRFormer uses the verified BirdGaze RTMPose/MMCV runtime plus the pinned authors' code.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
source_dir="$root/.external_pose_sources/hrformer"
revision=1245b88b5824fbd8cdb358b5ee909a4e537a2ef5
mkdir -p "$root/.external_pose_sources"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --no-checkout https://github.com/HRNet/HRFormer.git "$source_dir"
    git -C "$source_dir" checkout --detach "$revision"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] ||
    { echo "Wrong HRFormer revision at $source_dir" >&2; exit 1; }
python -c 'import torch, mmcv, mmengine, einops, timm; assert torch.__version__ == "2.7.0+cu128" and mmcv.__version__ == "2.2.0"'
echo "HRFormer checkout and runtime imports verified."
