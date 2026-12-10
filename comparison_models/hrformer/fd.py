"""Official HRFormer-B pose backbone and heatmap head on BirdGaze FD."""
_base_ = ['../common/heatmap_fd_base.py']

from comparison_models.additional_baselines import BASELINES
from comparison_models.hrformer.model import model_config, register_backbone

register_backbone()
model = dict(_delete_=True, **model_config())
work_dir = str(BASELINES['hrformer-b'].run_dir())
del BASELINES, model_config, register_backbone
