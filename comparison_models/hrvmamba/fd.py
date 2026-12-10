"""Official HRVMamba-Base COCO architecture with BirdGaze heatmap targets."""
_base_ = ['../common/heatmap_fd_base.py']

from comparison_models.additional_baselines import BASELINES
from comparison_models.hrvmamba.model import model_config, register_backbone

register_backbone()
model = dict(_delete_=True, **model_config())
work_dir = str(BASELINES['hrvmamba-base'].run_dir())
del BASELINES, model_config, register_backbone
