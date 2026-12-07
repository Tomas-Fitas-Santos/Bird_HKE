"""Bounded CUDA integration smoke test on real samples, no production weights.

Run from repository root; no dataset caching or full epoch is required.
"""
import argparse
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config.default import _C, update_config
from dataset.birdgaze import BirdGazeDataset
from models import get_pose_net
from lib.core.loss import build_pose_criterion
from lib.core.structured_training import train_structured
from lib.core.structured_loss import decode_simcc, average_simcc_flip, coordinates_to_source
from lib.utilities.reproducibility import seed_everything
from lib.utilities.training_performance import ParameterEMA, loader_options, validate_performance_config
from lib.utilities.utilities import get_optimizer


def build_smoke_config(args):
    """Resolve the actual smoke-test configuration without needing CUDA.

    YACS parses CLI values as Python literals, not YAML scalars; use repr
    for booleans so they are decoded as bool rather than str.
    """
    cfg = _C.clone()
    opts = ['GPUS', repr([args.gpu]), 'WORKERS', str(args.workers),
            'TRAIN.BATCH_SIZE_PER_GPU', str(args.batch), 'TRAIN.GRAD_ACCUM_STEPS', '0',
            'TEST.BATCH_SIZE_PER_GPU', str(args.val_batch),
            'PERFORMANCE.AMP_DTYPE', args.precision, 'CACHE.MODE', 'off',
            'EMA.ENABLED', repr(not args.no_ema)]
    if args.workers == 0:
        opts += ['DATALOADER.PERSISTENT_WORKERS', repr(False)]
    if args.root is not None:
        opts += ['DATASET.ROOT', args.root]
    update_config(cfg, SimpleNamespace(cfg=args.cfg, opts=opts, modelDir='', logDir=''))
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--val-batch', type=int, default=32)
    parser.add_argument('--updates', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--precision', choices=['fp32','bf16'], default='bf16')
    parser.add_argument('--no-ema', action='store_true')
    parser.add_argument('--diagnose-losses', action='store_true',
                        help='Report unweighted component gradient norms on 4 real samples')
    parser.add_argument('--root', default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.batch < 1 or 64 % args.batch != 0 or args.updates < 1 or args.val_batch < 1:
        raise ValueError('Batch must divide 64; updates and val-batch must be positive')
    torch.cuda.set_device(args.gpu)
    cfg = build_smoke_config(args)
    validate_performance_config(cfg, True)
    seed_everything(cfg.REPRODUCIBILITY.SEED, cfg.REPRODUCIBILITY.USE_DETERMINISTIC_ALGORITHMS,
                    cfg.REPRODUCIBILITY.WARN_ONLY)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cuda.matmul.allow_tf32 = cfg.REPRODUCIBILITY.ALLOW_TF32
    torch.backends.cudnn.allow_tf32 = cfg.REPRODUCIBILITY.ALLOW_TF32
    torch.set_float32_matmul_precision(cfg.REPRODUCIBILITY.MATMUL_PRECISION)
    model = get_pose_net(cfg, is_train=True).cuda()
    criterion = build_pose_criterion(cfg).cuda()
    opt = get_optimizer(cfg, model)
    ema = ParameterEMA(model, cfg.EMA.DECAY) if cfg.EMA.ENABLED else None
    tfm = T.Compose([T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
    dataset = BirdGazeDataset(cfg, cfg.DATASET.ROOT, cfg.DATASET.TRAIN_SET, True, tfm)
    generator = torch.Generator().manual_seed(cfg.REPRODUCIBILITY.SEED)
    subset = torch.utils.data.Subset(dataset, torch.randperm(len(dataset), generator=generator)
                                     [:64 * args.updates].tolist())
    loader = torch.utils.data.DataLoader(subset, batch_size=args.batch, shuffle=False,
                                         **loader_options(cfg))
    if args.diagnose_losses:
        # Diagnostic only, before the smoke update, never on test videos.
        sample_loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, subset.indices[:4]), batch_size=4)
        image, target, weight, _ = next(iter(sample_loader))
        image, target, weight = image.cuda(), target.cuda(), weight.cuda()
        model.train()
        out = model(image)
        components = criterion.loss_terms(out, target, weight) / criterion.counts(
            target, weight).to(device=image.device, dtype=torch.float32).clamp_min(1)
        probes = [('stem', model.conv1.weight),
                  ('local_projection', model.head.local_projection.project.weight)]
        if model.head.global_projection is not None:
            probes.append(('global_projection', model.head.global_projection.project.weight))
        for index, name in enumerate(('KL', 'absolute', 'relative')):
            if index == 2 and model.head.global_projection is None:
                continue
            grads = torch.autograd.grad(components[index], [p for _, p in probes],
                                        retain_graph=True, allow_unused=True)
            print(name, 'unweighted loss', float(components[index].detach()),
                  'gradient norms', {n: (float(g.detach().norm()) if g is not None else 0.)
                                     for (n, _), g in zip(probes, grads)})
        del out, components, grads, image, target, weight
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    train_structured(cfg, loader, model, criterion, opt, 0, 64 // args.batch, ema)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    print(f'Train: {len(subset)/elapsed:.2f} samples/s, '
          f'peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB, '
          f'peak reserved {torch.cuda.max_memory_reserved()/2**20:.1f} MiB')
    if ema is not None:
        assert ema.updates == (len(loader) + 64//args.batch - 1)//(64//args.batch)
    model.eval()
    valid = BirdGazeDataset(cfg, cfg.DATASET.ROOT, cfg.DATASET.TEST_SET, False, tfm)
    vloader = torch.utils.data.DataLoader(torch.utils.data.Subset(valid, range(min(len(valid),args.val_batch))),
                                          batch_size=args.val_batch, num_workers=0)
    image, target, weight, meta = next(iter(vloader))
    image = image.cuda()
    with torch.inference_mode():
        out = model(image)
        if cfg.TEST.FLIP_TEST:
            out = average_simcc_flip(out, model(image.flip(-1)), [0,2,1,3])
        xy, score = decode_simcc(out, criterion.split)
        src = coordinates_to_source(xy, meta['center'].numpy(), meta['scale'].numpy(),
                                    criterion.size, meta['bbox_offset'].numpy())
        assert torch.isfinite(xy).all() and torch.isfinite(score).all()
        assert src.shape == (len(image),4,2)
    print(f'PASS {cfg.MODEL.NAME}: forward/backward, optimizer, EMA, flip/decode; '
          f'peak reserved {torch.cuda.max_memory_reserved()/2**20:.1f} MiB')


if __name__ == '__main__':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    main()
