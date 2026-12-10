"""Official COCO RTMPose-L adapted to BirdGaze FD."""
_base_ = ['../common/additional_fd_base.py']

from comparison_models.additional_baselines import BASELINES
from comparison_models.rtmpose_l.model import model_config, training_pipeline

model = dict(_delete_=True, **model_config())
codec = model['head']['decoder']
num_keypoints = 4
stage2_num_epochs = 7
train_pipeline = training_pipeline(_base_.train_pipeline, model['head']['decoder'], final_stage=False)
final_pipeline = training_pipeline(_base_.train_pipeline, model['head']['decoder'], final_stage=True)
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
base_lr = 4e-3 * (64 / 1024)
optim_wrapper = dict(optimizer=dict(lr=base_lr))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-5, by_epoch=False, begin=0,
         end=1000 * _base_.optim_wrapper.accumulative_counts),
    dict(type='CosineAnnealingLR', by_epoch=True, begin=50, end=100,
         T_max=50, eta_min=base_lr * 0.05, convert_to_iter_based=True),
]
auto_scale_lr = dict(enable=False, base_batch_size=1024)
custom_hooks = [*_base_.custom_hooks, dict(
    type='BirdGazePhotometricStageHook', switch_epoch=100 - stage2_num_epochs, switch_pipeline=final_pipeline)]
work_dir = str(BASELINES['rtmpose-l'].run_dir())
del BASELINES, model_config, training_pipeline
