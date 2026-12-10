"""Official HRVMamba-Base COCO architecture with BirdGaze heatmap targets."""
_base_ = ['../common/heatmap_fd_base.py']

from comparison_models.additional_baselines import BASELINES
from comparison_models.hrvmamba.model import (
    model_config, register_backbone, register_runtime_hook,
)

register_backbone()
register_runtime_hook()
model = dict(_delete_=True, **model_config())
# The pinned upstream runtime does not request strict deterministic kernels.
# Retain the BirdGaze seed and stochastic training, but avoid the slow
# deterministic CUDA bilinear-interpolation decomposition in PyTorch 2.7.
# This changes the recipe hash: start a new run, never resume an old recipe.
randomness = dict(seed=2026, deterministic=False)
custom_hooks = [dict(type='HRVMambaRNGCheckpointHook')]
work_dir = str(BASELINES['hrvmamba-base'].run_dir())
del BASELINES, model_config, register_backbone, register_runtime_hook
