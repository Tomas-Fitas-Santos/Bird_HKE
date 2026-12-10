"""Shared configuration for new baselines using the existing BirdGaze MMEngine protocol."""
_base_ = ['../rtmpose/birdgaze_rtmpose_m.py']

import os

if _base_.scenario != 'FD':
    raise ValueError('This baseline supports only the FD scenario')

train_batch_size = int(os.environ.get('BIRD_HKE_FD_MICROBATCH', '32'))
if train_batch_size not in (1, 2, 4, 8, 16, 32):
    raise ValueError('BIRD_HKE_FD_MICROBATCH must be 1, 2, 4, 8, 16 or 32')
train_dataloader = dict(batch_size=train_batch_size)
val_dataloader = dict(batch_size=train_batch_size)
test_dataloader = dict(batch_size=train_batch_size)
optim_wrapper = dict(type='BirdGazeAmpEpochOptimWrapper', microbatch_size=train_batch_size,
                     accumulative_counts=64 // train_batch_size, dtype='float16',
                     loss_scale=dict(init_scale=512.0))
custom_imports = dict(imports=[*_base_.custom_imports.imports,
                               'comparison_models.common.additional_fd_protocol'])

custom_hooks = [dict(hook, type='BirdGazeFDRNGCheckpointHook')
                if hook['type'] == 'BirdGazeRNGCheckpointHook' else dict(hook)
                for hook in _base_.custom_hooks]
