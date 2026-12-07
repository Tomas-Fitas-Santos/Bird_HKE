"""Opt-in execution helpers; no changes to architecture or data augmentation."""
import functools
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from .reproducibility import seed_worker


def validate_performance_config(cfg, use_cuda):
    p, d, c, e = cfg.PERFORMANCE, cfg.DATALOADER, cfg.CACHE, cfg.EMA
    if p.AMP_DTYPE not in ('fp32', 'bf16'):
        raise ValueError('PERFORMANCE.AMP_DTYPE must be fp32 or bf16')
    if p.AMP_DTYPE == 'bf16':
        if not use_cuda:
            raise ValueError('BF16 performance profile requires CUDA')
        for index in cfg.GPUS:
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(f'GPU {index} does not support BF16; use fp32')
    if p.FUSED_ADAMW and (not use_cuda or cfg.TRAIN.OPTIMIZER != 'adamw'):
        raise ValueError('FUSED_ADAMW requires CUDA and AdamW')
    if cfg.WORKERS < 0 or d.PREFETCH_FACTOR < 1 or d.OPENCV_THREADS < 0:
        raise ValueError('Invalid DataLoader configuration')
    if d.PERSISTENT_WORKERS and cfg.WORKERS == 0:
        raise ValueError('Persistent workers require WORKERS > 0')
    if c.MODE not in ('off', 'jpeg', 'decoded') or (c.MODE != 'off' and (not c.ROOT or c.MAX_GB <= 0)):
        raise ValueError('Cache needs a valid mode, ROOT and positive MAX_GB')
    if not 0 <= e.DECAY < 1:
        raise ValueError('EMA decay must be in [0, 1)')


def _init_worker(worker_id, opencv_threads):
    seed_worker(worker_id)
    if opencv_threads:
        import cv2
        cv2.setNumThreads(opencv_threads)


def loader_options(cfg):
    options = dict(num_workers=cfg.WORKERS, pin_memory=cfg.PIN_MEMORY,
                   worker_init_fn=functools.partial(
                       _init_worker, opencv_threads=cfg.DATALOADER.OPENCV_THREADS))
    if cfg.WORKERS:
        options.update(persistent_workers=cfg.DATALOADER.PERSISTENT_WORKERS,
                       prefetch_factor=cfg.DATALOADER.PREFETCH_FACTOR)
    return options


class EpochSeededDataset(Dataset):
    """Stateless augmentation RNG for persistent workers and epoch-boundary resume.

    The sampler has its own saved generator. Workers share only an epoch
    counter, not mutable augmentation streams. This is a new, explicit RNG
    protocol; it is not bitwise identical to historical worker-stream RNG.
    """
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch.fill_(int(epoch))

    def __getitem__(self, index):
        # SplitMix64-style mixing; no Python hash randomization.
        mask = (1 << 64) - 1
        value = (self.seed + int(self.epoch) * 0x9E3779B97F4A7C15 + int(index)) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        random.seed(value)
        np.random.seed(value % (2 ** 32))
        torch.random.default_generator.manual_seed(value)
        return self.dataset[index]


def float_outputs(value):
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: float_outputs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [float_outputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(float_outputs(item) for item in value)
    return value


@torch.no_grad()
def gpu_heatmap_accuracy(output, target, threshold=0.5):
    """Return sum of per-joint accuracies and count, matching legacy accuracy.

    Legacy normalization order [height, width] and boundary exclusion
    (>1 on both target coordinates) are intentionally preserved.
    """
    height, width = output.shape[-2:]

    def coordinates(heatmaps):
        peak, idx = heatmaps.detach().flatten(2).max(dim=-1)
        xy = torch.stack((idx % width, idx // width), dim=-1).to(torch.float64)
        return xy * (peak > 0).unsqueeze(-1)

    pred, gt = coordinates(output), coordinates(target)
    scale = pred.new_tensor([height / 10.0, width / 10.0])
    valid = (gt > 1).all(dim=-1)
    distance = torch.linalg.vector_norm(pred / scale - gt / scale, dim=-1)
    counts = valid.sum(dim=0)
    hits = ((distance < threshold) & valid).sum(dim=0)
    return (hits / counts.clamp_min(1)).sum(), (counts > 0).sum()


def accumulation_sample_weight(loader, index, accum, current_count):
    """Sample-weighted last partial group for the native batch-mean loss."""
    batch = loader.batch_size
    total = len(loader.sampler)
    if loader.drop_last:
        total = (total // batch) * batch
    start = (index // accum) * accum * batch
    group = min(accum * batch, total - start)
    if group <= 0 or current_count > group:
        raise RuntimeError('Unexpected accumulation group size')
    return current_count / group


class ParameterEMA:
    """Fixed-decay FP32 parameter average; copy (not average) model buffers.

    Kept on the model device. Regular validation selects the checkpoint;
    matching EMA weights are exported at that same epoch.
    """
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.updates = 0
        module = model.module if hasattr(model, 'module') else model
        self.shadow = {}
        self.parameter_names = set(dict(module.named_parameters()))
        for name, value in module.state_dict().items():
            self.shadow[name] = (value.detach().float().clone()
                                 if name in self.parameter_names and value.is_floating_point()
                                 else value.detach().clone())

    @torch.no_grad()
    def update(self, model):
        module = model.module if hasattr(model, 'module') else model
        groups = {}
        for name, value in module.state_dict().items():
            target = self.shadow[name]
            if name in self.parameter_names and value.is_floating_point():
                key = (target.device, target.dtype)
                a, b = groups.setdefault(key, ([], []))
                a.append(target)
                b.append(value.detach().to(dtype=target.dtype))
            else:
                target.copy_(value)
        for a, b in groups.values():
            torch._foreach_lerp_(a, b, 1.0 - self.decay)
        self.updates += 1

    def weights(self):
        return self.shadow

    def state_dict(self):
        return {'decay': self.decay, 'updates': self.updates, 'shadow': self.shadow}

    @torch.no_grad()
    def load_state_dict(self, state):
        if float(state['decay']) != self.decay or state['shadow'].keys() != self.shadow.keys():
            raise ValueError('EMA checkpoint is incompatible')
        for name, value in state['shadow'].items():
            if value.shape != self.shadow[name].shape:
                raise ValueError(f'EMA shape mismatch: {name}')
            self.shadow[name].copy_(value)
        self.updates = int(state['updates'])
