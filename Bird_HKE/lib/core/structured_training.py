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
from core.adaptive_balance import token_gradient_statistics

logger = logging.getLogger(__name__)


def _device(model):
    return next(model.parameters()).device


def train_structured(cfg, loader, model, criterion, optimizer, epoch, grad_accum_steps, ema=None):
    model.train()
    device = _device(model)
    amp = cfg.PERFORMANCE.AMP_DTYPE == 'bf16'
    accum = max(1, int(grad_accum_steps or 1))
    balance = criterion.balancer
    if balance.enabled and isinstance(model, torch.nn.DataParallel) and len(model.device_ids) > 1:
        raise ValueError('Token-gradient balancing requires one GPU per training process')
    iterator = iter(loader)
    epoch_terms = torch.zeros(3, device=device)
    epoch_counts = torch.zeros(3, dtype=torch.long, device=device)
    metric = torch.zeros(2, device=device)
    pair_counts = torch.zeros(6, dtype=torch.long)
    valid_hist = torch.zeros(5, dtype=torch.long)
    pairs_cpu = criterion.pairs.cpu()
    objective_sum = torch.zeros((), device=device)
    grad_norm_sum = torch.zeros((), device=device)
    grad_norm_max = torch.zeros((), device=device)
    clipped = torch.zeros((), device=device)
    annotation_counts = torch.zeros(3, dtype=torch.long)
    samples = step = skipped = skipped_micro = updates = 0
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=cfg.PERFORMANCE.SET_TO_NONE)
    while True:
        group = list(itertools.islice(iterator, accum))
        if not group:
            break
        micro_counts = [criterion.counts(t, w) for _, t, w, _ in group]
        counts_cpu = torch.stack(micro_counts).sum(0)
        counts = counts_cpu.to(device)
        support = [c.tolist() for c in micro_counts]
        # Include skipped samples in coverage diagnostics.
        for _, target, weight, meta in group:
            valid = coordinate_mask(target, weight, criterion.size)
            a, b = pairs_cpu
            pair_counts += (valid[:, a] & valid[:, b]).sum(0)
            valid_hist += torch.bincount(valid.sum(-1), minlength=5)
            if 'coordinate_valid' in meta:
                raw = meta['coordinate_valid'][..., 0] > 0
                annotation_counts += torch.stack((raw.sum(), valid.sum(), (raw & ~valid).sum()))
            samples += target.size(0)
        step += len(group)
        if int(counts_cpu[0]) == 0:
            skipped += 1
            skipped_micro += len(group)
            continue
        due = [b for b in (0, 1) if balance.due(b, int(counts_cpu[b + 1]))]
        # Use the first microbatch supporting all due objectives first.
        # Deterministic reordering avoids an extra backbone forward and
        # makes weights constant throughout the effective batch.
        order = list(range(len(group)))
        if due:
            probe = next(i for i, sc in enumerate(support) if all(sc[b + 1] > 0 for b in due))
            order.remove(probe)
            order.insert(0, probe)
        group_terms = torch.zeros(3, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        weights = tuple(balance.weights)
        for pos, index in enumerate(order):
            image, target, weight, meta = group[index]
            if support[index][0] == 0:
                skipped_micro += 1
                continue
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True)
            measure = bool(due and pos == 0)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                output = model(image, return_tokens=True) if measure else model(image)
            tokens = {}
            if measure:
                tokens[0] = output.pop('local_tokens')
                if 'global_tokens' in output:
                    tokens[1] = output.pop('global_tokens')
            output = float_outputs(output)
            terms = criterion.loss_terms(output, target, weight)
            if measure:
                components = terms / counts.to(terms).clamp_min(1)
                observations = token_gradient_statistics(components, tokens, due, balance.eps)
                for branch, (primary, auxiliary, cosine) in observations.items():
                    balance.observe(branch, primary, auxiliary, cosine)
                weights = tuple(balance.weights)
                if balance.updates == 0 or balance.updates % max(1, cfg.PRINT_FREQ) == 0:
                    logger.info('Balance update %d: weights=%s token gradients=%s',
                                balance.updates, weights, observations)
                del components
            loss, _ = criterion.weighted(terms, counts, weights)
            finite = finite & torch.isfinite(loss.detach())
            loss.backward()
            group_terms += terms.detach()
            with torch.no_grad():
                xy, score = decode_simcc(output, criterion.split)
                valid = coordinate_mask(target, weight, criterion.size)
                error = torch.linalg.vector_norm((xy - target) / target.new_tensor(criterion.size), dim=-1)
                metric[0] += ((error <= .05) & valid & (score > 0)).sum()
                metric[1] += valid.sum()
            del output, terms, loss, tokens
        clip = cfg.TRAIN.CLIP_GRAD_NORM
        if clip > 0:
            norms = clip_pose_and_auxiliary_gradients(model, max_norm=clip)
            for norm in norms.values():
                finite = finite & torch.isfinite(norm)
            pose_norm = norms.get('pose', torch.zeros((), device=device)).detach()
            grad_norm_sum += pose_norm
            grad_norm_max = torch.maximum(grad_norm_max, pose_norm)
            clipped += (pose_norm > clip)
        else:
            for p in model.parameters():
                if p.grad is not None:
                    finite = finite & torch.isfinite(p.grad).all()
        if not bool(finite):
            raise FloatingPointError(f'Non-finite structured loss/gradient at epoch {epoch}, batch {step}')
        optimizer.step()
        balance.step()
        updates += 1
        if ema is not None:
            ema.update(model)
        optimizer.zero_grad(set_to_none=cfg.PERFORMANCE.SET_TO_NONE)
        epoch_terms += group_terms
        epoch_counts += counts
        objective_sum += criterion.weighted(group_terms, counts, weights)[0]
        if updates == 1 or step % max(1, cfg.PRINT_FREQ) < accum or step == len(loader):
            components = epoch_terms / epoch_counts.to(epoch_terms).clamp_min(1)
            vals = torch.cat((objective_sum[None] / updates, components, metric)).cpu().tolist()
            logger.info('Epoch %d [%d/%d] mean update loss %.6f KL %.6f local %.6f struct %.6f '
                        'weights=(%.5f,%.5f) crop PCK@.05 %.4f speed %.1f samples/s',
                        epoch, step, len(loader), *vals[:4], *weights, vals[4] / max(1, vals[5]),
                        samples / max(1e-6, time.monotonic() - start))
    logger.info('Valid joints per sample (0..4): %s; pairs (01,02,03,12,13,23): %s',
                valid_hist.tolist(), pair_counts.tolist())
    logger.info('Supervised updates %d; skipped groups %d; skipped microbatches %d; '
                'pre-transform valid / post-transform valid / lost valid coordinates %s; '
                'preclip mean %.6g max %.6g clipped fraction %.4f (clip=%g); balance=%s',
                updates, skipped, skipped_micro, annotation_counts.tolist(),
                float(grad_norm_sum / max(1, updates)), float(grad_norm_max),
                float(clipped / max(1, updates)), cfg.TRAIN.CLIP_GRAD_NORM, balance.state_dict())
    if updates == 0:
        logger.warning('No supervised optimizer updates in this epoch')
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
