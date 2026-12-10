"""The shared HRVMamba/HRFormer heatmap recipe with existing BirdGaze geometry."""
_base_ = ['./additional_fd_base.py']

codec = dict(type='MSRAHeatmap', input_size=(256, 256), heatmap_size=(64, 64), sigma=2)
train_pipeline = [
    dict(transform, encoder=codec) if transform['type'] == 'GenerateTarget' else dict(transform)
    for transform in _base_.train_pipeline
]
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
optim_wrapper = dict(
    loss_is_mean=True,
    optimizer=dict(type='AdamW', lr=5e-4 * (64 / 256), betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(_delete_=True,
                       custom_keys={'relative_position_bias_table': dict(decay_mult=0.)}),
    clip_grad=None,
)
param_scheduler = [
    dict(type='LinearLR', begin=0, end=500 * _base_.optim_wrapper.accumulative_counts,
         start_factor=0.001, by_epoch=False),
    dict(type='MultiStepLR', begin=0, end=100, milestones=[81, 95], gamma=0.1, by_epoch=True),
]
auto_scale_lr = dict(enable=False, base_batch_size=256)
custom_hooks = [dict(type='BirdGazeFDRNGCheckpointHook')]
