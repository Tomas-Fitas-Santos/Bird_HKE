"""Train and validate the new SimCC family through the existing run manager."""
import itertools
import logging
import os
import time

import numpy as np
import torch

from core.structured_loss import (coordinate_mask, decode_simcc, average_simcc_flip,
                                  coordinates_to_source)
from utilities.utilities import clip_pose_and_auxiliary_gradients
from utilities.training_performance import float_outputs

logger = logging.getLogger(__name__)


def _device(model):
    return next(model.parameters()).device


def train_structured(cfg, loader, model, criterion, optimizer, epoch, grad_accum_steps, ema=None):
    model.train()
    device = _device(model)
    amp = cfg.PERFORMANCE.AMP_DTYPE == 'bf16'
    accum = max(1, int(grad_accum_steps or 1))
    iterator = iter(loader)
    epoch_terms = torch.zeros(3, device=device)
    epoch_counts = torch.zeros(3, dtype=torch.long, device=device)
    metric = torch.zeros(2, device=device)
    pair_counts = torch.zeros(6, dtype=torch.long, device=device)
    valid_hist = torch.zeros(5, dtype=torch.long, device=device)
    samples = step = 0
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=cfg.PERFORMANCE.SET_TO_NONE)
    while True:
        group = list(itertools.islice(iterator, accum))
        if not group:
            break
        # Count on the CPU before transferring the group, so all microbatches
        # use exactly the same denominators (including the partial last group).
        counts = torch.stack([criterion.counts(t, w) for _, t, w, _ in group]).sum(0).to(device)
        group_terms = torch.zeros(3, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for image, target, weight, meta in group:
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                output = model(image)
            output = float_outputs(output)
            terms = criterion.loss_terms(output, target, weight)
            loss, _ = criterion.weighted(terms, counts)
            finite = finite & torch.isfinite(loss.detach())
            loss.backward()
            group_terms += terms.detach()
            with torch.no_grad():
                xy, score = decode_simcc(output, criterion.split)
                valid = coordinate_mask(target, weight, criterion.size)
                error = torch.linalg.vector_norm((xy - target) / target.new_tensor(criterion.size), dim=-1)
                metric[0] += ((error <= .05) & valid & (score > 0)).sum()
                metric[1] += valid.sum()
                a, b = criterion.pairs.to(device)
                pair_counts += (valid[:, a] & valid[:, b]).sum(0)
                valid_hist += torch.stack([(valid.sum(-1) == n).sum() for n in range(5)])
            samples += image.size(0)
            step += 1
        # Reject non-finite updates in both FP32 and BF16; gradients are clipped
        # only after the entire effective batch has been accumulated.
        clip = cfg.TRAIN.CLIP_GRAD_NORM
        if clip > 0:
            norms = clip_pose_and_auxiliary_gradients(model, max_norm=clip)
            for norm in norms.values():
                finite = finite & torch.isfinite(norm)
        else:
            for p in model.parameters():
                if p.grad is not None:
                    finite = finite & torch.isfinite(p.grad).all()
        if not bool(finite):
            raise FloatingPointError(f'Non-finite structured loss/gradient at epoch {epoch}, batch {step}')
        optimizer.step()
        if ema is not None:
            ema.update(model)
        optimizer.zero_grad(set_to_none=cfg.PERFORMANCE.SET_TO_NONE)
        epoch_terms += group_terms
        epoch_counts += counts
        if step <= accum or step % max(1, cfg.PRINT_FREQ) < accum or step == len(loader):
            total, components = criterion.weighted(epoch_terms, epoch_counts)
            vals = torch.cat((total[None], components, metric)).cpu().tolist()
            logger.info('Epoch %d [%d/%d] loss %.6f KL %.6f local %.6f struct %.6f '
                        'crop PCK@.05 %.4f speed %.1f samples/s',
                        epoch, step, len(loader), *vals[:4], vals[4] / max(1, vals[5]),
                        samples / max(1e-6, time.monotonic() - start))
    logger.info('Valid joints per sample (0..4): %s; pairs (01,02,03,12,13,23): %s',
                valid_hist.cpu().tolist(), pair_counts.cpu().tolist())
    return float((metric[0] / metric[1].clamp_min(1)).item())


@torch.inference_mode()
def validate_structured(cfg, loader, dataset, model, criterion, output_dir, epoch):
    model.eval()
    device = _device(model)
    predictions = []
    boxes = []
    image_paths = []
    num = cfg.MODEL.NUM_JOINTS
    total_terms = torch.zeros(3, device=device)
    counts = torch.zeros(3, dtype=torch.long, device=device)
    indices = list(range(num))
    for a, b in dataset.flip_pairs:
        indices[a], indices[b] = indices[b], indices[a]
    for image, target, weight, meta in loader:
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        weight = weight.to(device, non_blocking=True)
        output = model(image)
        if cfg.TEST.FLIP_TEST:
            output = average_simcc_flip(output, model(image.flip(-1)), indices)
        xy, scores = decode_simcc(output, criterion.split)
        coords = coordinates_to_source(xy, meta['center'].numpy(), meta['scale'].numpy(),
                                       criterion.size, meta['bbox_offset'].numpy())
        predictions.append(np.concatenate([coords, scores.cpu().numpy()[..., None]], axis=-1))
        c, s = meta['center'].numpy(), meta['scale'].numpy()
        boxes.append(np.concatenate([c, s, np.prod(s * 200, axis=1)[:, None],
                                     meta['score'].numpy().reshape(-1, 1)], axis=1))
        image_paths.extend(meta['image'])
        total_terms += criterion.loss_terms(output, target, weight)
        counts += criterion.counts(target, weight)
    if not predictions:
        raise RuntimeError('Empty validation split')
    predictions = np.concatenate(predictions, axis=0)
    if len(predictions) != len(dataset):
        raise RuntimeError('Validation must evaluate the complete split')
    os.makedirs(output_dir, exist_ok=True)
    name_values, perf = dataset.evaluate(cfg, predictions, output_dir, np.concatenate(boxes),
                                         image_paths, [], [])
    logger.info('Validation epoch %d: final SimCC KL %.6f; %s', epoch,
                float((total_terms[0] / counts[0].clamp_min(1)).item()), name_values)
    return name_values, perf
