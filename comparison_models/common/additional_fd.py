"""Evidence and disposable actual-data training checks for the new FD models."""
from __future__ import annotations

import argparse
from copy import deepcopy
from importlib import metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from comparison_models.additional_baselines import BASELINES
from comparison_models.common.birdgaze.conversion import sha256
from model_paths import REPO_ROOT

FD_COUNTS = {'train': 77740, 'val': 8821}


def additional_recipe(current, baseline, dataset):
    for split, expected in FD_COUNTS.items():
        path = dataset / 'annot' / f'{split}.json'
        found = len(json.loads(path.read_text(encoding='utf-8')))
        if found != expected:
            raise ValueError(f'FD {split}: expected {expected:,} records, found {found:,}')
    packages = {'hrvmamba': ('DCNv4', 'selective-scan', 'triton', 'timm', 'einops', 'fvcore'),
                'hrformer': ('timm', 'einops'),
                'rtmpose_l': ('albumentations', 'opencv-python-headless', 'scikit-image',
                              'scikit-learn', 'qudida')}
    common = REPO_ROOT / 'comparison_models/common'
    local = baseline.config.parent
    files = [common / name for name in ('additional_fd_base.py', 'additional_fd_protocol.py',
                                        'heatmap_fd_base.py')]
    files.extend([local / 'model.py', baseline.checkout / baseline.source_config])
    if baseline.package == 'hrvmamba':
        files.append(local / 'prepare_dcnv4.py')
    # The inherited legacy config defines the crop, metainfo and checkpoint protocol.
    files.append(REPO_ROOT / 'comparison_models/rtmpose/birdgaze_rtmpose_m.py')
    result = deepcopy(current)
    result.update(model=baseline.name, architecture_source=baseline.revision,
                  microbatch=int(os.environ.get('BIRD_HKE_FD_MICROBATCH', '32')),
                  effective_batch=64)
    if baseline.package == 'hrvmamba':
        result['oflex_source'] = '2ed52ead062a51a64521ed3871d52914bf532876'
    result['runtime_packages'].update({name: metadata.version(name) for name in packages[baseline.package]})
    for path in files:
        result['files_sha256'][path.relative_to(REPO_ROOT).as_posix()] = sha256(path)
    return result


def build_config(model_id):
    from mmengine.config import Config
    from mmengine.utils import import_modules_from_strings
    from mmpose.utils import register_all_modules

    os.environ.setdefault('BIRDGAZE_SCENARIO', 'FD')
    os.environ.setdefault('BIRD_HKE_REPO_ROOT', str(REPO_ROOT))
    register_all_modules(init_default_scope=True)
    spec = BASELINES[model_id]
    cfg = Config.fromfile(str(spec.config))
    import_modules_from_strings(**cfg.custom_imports)
    if cfg.model.head.out_channels != 4 or tuple(cfg.model.head.decoder.input_size) != (256, 256):
        raise ValueError('Expected four landmarks at 256 x 256')
    if cfg.get('load_from') is not None or cfg.model.backbone.get('init_cfg') is not None:
        raise ValueError('Pretrained weights are outside the FD recipe')
    if cfg.train_cfg.max_epochs != 100 or cfg.train_cfg.val_interval != 1 or cfg.randomness.seed != 2026:
        raise ValueError('Expected 100 epochs, seed 2026 and validation every epoch')
    if cfg.train_dataloader.batch_size * cfg.optim_wrapper.accumulative_counts != 64:
        raise ValueError('Expected effective batch 64')
    return cfg


def choose_examples(cfg):
    """Check FD coverage and exercise the real mask and eye-swap transform."""
    import numpy as np
    from mmpose.registry import DATASETS, KEYPOINT_CODECS, TRANSFORMS

    subsets = {}
    for split, expected in FD_COUNTS.items():
        config = cfg[f'{split}_dataloader'].dataset
        dataset = DATASETS.build(config)
        if len(dataset) != expected:
            raise ValueError(f'{split}: expected {expected:,} records, loaded {len(dataset):,}')
        if tuple(dataset.metainfo['flip_indices']) != (0, 2, 1, 3):
            raise ValueError('Wrong BirdGaze flip order')
        exported = json.loads(Path(config.ann_file).read_text(encoding='utf-8'))
        occluded_count = sum(a['keypoints'][2::3].count(1) for a in exported['annotations'])
        required = {'missing', 'negative_scale'}
        if split == 'train':
            required.add('zero_scale')
        if occluded_count:
            required.add('occluded')
        examples = {'first': 0}
        for index in range(len(dataset)):
            row = dataset.get_data_info(index)
            visibility = np.asarray(row['raw_ann_info']['keypoints']).reshape(4, 3)[:, 2]
            if (visibility == 0).any():
                examples.setdefault('missing', index)
            if (visibility == 1).any():
                np.testing.assert_array_equal(row['keypoints_visible'][0], visibility > 0)
                examples.setdefault('occluded', index)
            if row['birdgaze_negative_scale']:
                examples.setdefault('negative_scale', index)
            if row['birdgaze_zero_scale']:
                examples.setdefault('zero_scale', index)
            if required <= examples.keys():
                break
        if not required <= examples.keys():
            raise ValueError(f'Could not find special FD {split} records: {examples}')
        for index in set(examples.values()):
            sample = dataset[index]
            if tuple(sample['inputs'].shape) != (3, 256, 256):
                raise ValueError(f'Wrong preprocessing shape for {split}:{index}')
            if split == 'train':
                data = sample['data_samples']
                weights = data.gt_instance_labels.keypoint_weights
                if tuple(weights.shape) != (1, 4):
                    raise ValueError('Wrong landmark weight shape')
                raw = dataset.get_data_info(index)
                mask = np.asarray(raw['raw_ann_info']['keypoints']).reshape(4, 3)[:, 2] == 0
                if data.metainfo.get('flip', False):
                    mask = mask[[0, 2, 1, 3]]
                if bool(weights[0, mask].any()):
                    raise ValueError('An unannotated keypoint contributes to training')
                if cfg.model.head.type == 'RTMCCHead':
                    for axis in ('x', 'y'):
                        if tuple(data.gt_instance_labels.get(f'keypoint_{axis}_labels').shape) != (1, 4, 512):
                            raise ValueError('Wrong SimCC target size')
                elif tuple(data.gt_fields.heatmaps.shape) != (4, 64, 64):
                    raise ValueError('Wrong Gaussian heatmap target size')
        print(f'{split}: {len(dataset):,} actual records, {occluded_count:,} flagged occluded '
              f'landmarks; preprocessing examples {examples}', flush=True)
        subsets[split] = list(dict.fromkeys(examples.values()))

    flip = TRANSFORMS.build(dict(type='RandomFlip', direction='horizontal', prob=1.0))
    point = np.array([[[10., 20.], [30., 40.], [50., 60.], [70., 80.]]], dtype=np.float32)
    result = flip(dict(img=np.zeros((256, 256, 3), dtype=np.uint8), img_shape=(256, 256),
                       keypoints=point.copy(), keypoints_visible=np.array([[1., 0., 1., 1.]]),
                       flip_indices=[0, 2, 1, 3]))
    reflected = point[:, [0, 2, 1, 3]].copy()
    reflected[..., 0] = 255 - reflected[..., 0]
    np.testing.assert_array_equal(result['keypoints'], reflected)
    np.testing.assert_array_equal(result['keypoints_visible'], [[1., 1., 0., 1.]])
    codec = KEYPOINT_CODECS.build(cfg.model.head.decoder)
    # COCO 2 and 1 retain supervision; 0 means no coordinates. Our FD export
    # currently has no flag-1 instances, so exercise that case separately.
    weights = codec.encode(point, np.minimum([[2., 1., 0., 2.]], 1.))['keypoint_weights']
    np.testing.assert_array_equal(weights, [[1., 1., 0., 1.]])
    return subsets


def smoke(cfg, model_id, examples):
    import math
    import torch
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    from mmengine.optim import AmpOptimWrapper

    class Probe(Hook):
        def __init__(self, expected_epoch):
            self.expected_epoch = expected_epoch
            self.updates = 0
            self.finite_gradients = set()
            self.nonzero_gradients = set()

        def before_train(self, runner):
            if runner.epoch != self.expected_epoch:
                raise RuntimeError(f'Resume epoch is {runner.epoch}, expected {self.expected_epoch}')
            if not isinstance(runner.optim_wrapper, AmpOptimWrapper):
                raise RuntimeError('Smoke must exercise native MMEngine AMP')
            candidates = dict(runner.model.named_parameters())
            names = [name for name in candidates if name.startswith('head.') and
                     name.endswith('final_layer.weight')]
            if len(names) != 1:
                raise RuntimeError(f'Unexpected model head: {names}')
            if model_id == 'hrvmamba-base':
                for suffix in ('offset_mask.weight', 'A_logs'):
                    names.append(next(name for name in candidates if name.endswith(suffix)))
            def check_shape(shape):
                def verify(_, inputs, output):
                    if tuple(output.shape[1:]) != shape or not torch.isfinite(output).all():
                        raise RuntimeError(f'Unexpected model output {tuple(output.shape)}')
                return verify
            head = runner.model.head
            if model_id == 'rtmpose-l':
                for layer in (head.cls_x, head.cls_y):
                    layer.register_forward_hook(check_shape((4, 512)))
            else:
                head.final_layer.register_forward_hook(check_shape((4, 64, 64)))
            self.weight = candidates[names[0]]
            self.previous = self.weight.detach().clone()
            for name in names:
                def check(gradient, name=name):
                    if torch.isfinite(gradient).all():
                        self.finite_gradients.add(name)
                        if gradient.abs().max().item() > 0:
                            self.nonzero_gradients.add(name)
                candidates[name].register_hook(check)
            self.expected_gradients = set(names)
            # DCNv4 starts with zero modulation, so A can legitimately have
            # zero gradients early in scratch training. The separate OFlex
            # check verifies a nonzero gradient on a nonzero state sequence.
            self.expected_nonzero = {name for name in names if not name.endswith('A_logs')}

        def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if not math.isfinite(float(outputs['loss'])):
                raise RuntimeError('Nonfinite training loss')
            current = self.weight.detach()
            changed = not torch.equal(current, self.previous)
            if changed and not runner.optim_wrapper.should_update():
                raise RuntimeError('Optimizer updated inside an unfinished accumulation group')
            if changed:
                self.updates += 1
                self.previous = current.clone()

        def after_val_epoch(self, runner, metrics=None):
            if not math.isfinite(float(metrics['birdgaze/PCK'])):
                raise RuntimeError('Validation did not produce the checkpoint-selection metric')
            print(f"Validation and decoding: birdgaze/PCK={metrics['birdgaze/PCK']}", flush=True)

    def run(folder, epochs, restart=None):
        config = deepcopy(cfg)
        config.work_dir = folder
        config.log_level = 'WARNING'
        config.train_cfg.max_epochs = epochs
        config.optim_wrapper.images_per_epoch = len(examples['train'])
        config.train_dataloader.dataset.indices = examples['train']
        config.val_dataloader.dataset.indices = examples['val']
        config.val_dataloader.batch_size = min(cfg.val_dataloader.batch_size, len(examples['val']))
        config.resume = restart is not None
        config.load_from = str(restart) if restart else None
        # The production loaders use the configured workers. A disposable
        # smoke over a handful of samples runs in-process for readable errors.
        config.train_dataloader.num_workers = config.val_dataloader.num_workers = 0
        runner = Runner.from_cfg(config)
        probe = Probe(1 if restart else 0)
        runner.register_hook(probe)
        runner.train()
        missing = probe.expected_gradients - probe.finite_gradients
        zero = probe.expected_nonzero - probe.nonzero_gradients
        if missing or zero:
            raise RuntimeError(f'Missing finite gradients: {missing}; zero gradients: {zero}')
        if probe.updates < epochs - probe.expected_epoch:
            raise RuntimeError(f'Missing finite optimizer updates: {probe.updates}')
        return probe.updates

    with TemporaryDirectory(prefix='birdhke-fd-smoke-') as work:
        initial_updates = run(work, 1)
        checkpoint = Path(work) / 'epoch_1.pth'
        if not checkpoint.is_file():
            raise RuntimeError('The normal checkpoint hook did not save epoch 1')
        torch.cuda.empty_cache()
        resumed_updates = run(work, 3, checkpoint)
    print(f'PASS AMP, accumulation, checkpoint resume and {initial_updates + resumed_updates} '
          f'optimizer updates at physical batch {cfg.train_dataloader.batch_size}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=BASELINES, required=True)
    parser.add_argument('--data-only', action='store_true')
    args = parser.parse_args()
    cfg = build_config(args.model)
    examples = choose_examples(cfg)
    if args.data_only:
        return
    if args.model == 'hrvmamba-base':
        from comparison_models.hrvmamba.model import verify_oflex_backward
        verify_oflex_backward()
    microbatch = cfg.train_dataloader.batch_size
    count = max(2 * microbatch + 1, len(examples['train']))
    examples['train'].extend(i for i in range(count) if i not in examples['train'])
    examples['train'] = examples['train'][:count]
    smoke(cfg, args.model, examples)


if __name__ == '__main__':
    main()
