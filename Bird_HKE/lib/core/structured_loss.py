"""FP32 vectorized SimCC labels, KL, and masked absolute / relative losses.

Gaussian label shape and temperature convention follow the pinned MMPose
SimCCLabel / KLDiscretLoss. Unlike the upstream sum-over-batch / K reduction,
we divide by valid landmarks across the effective group, not all possible
landmarks. Auxiliary losses use actual valid coordinate counts.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lib.utilities.transforms import transform_preds
from .adaptive_balance import AdaptiveAuxiliaryBalance


def coordinate_mask(target, weight, image_size):
    valid = (weight[..., 0] > 0.5) & torch.isfinite(target).all(-1)
    bounds = target.new_tensor(image_size)
    return valid & ((target >= 0) & (target < bounds)).all(-1)


def gaussian_simcc(target, valid, size, split, sigma):
    safe = torch.where(valid.unsqueeze(-1), target.float(), 0.)
    centers = torch.round(safe * split)
    labels = []
    for axis, length in enumerate(size):
        grid = torch.arange(round(length * split), device=target.device, dtype=torch.float32)
        label = torch.exp(-((grid - centers[..., axis, None]) ** 2) / (2 * sigma ** 2))
        labels.append(label * valid.unsqueeze(-1))
    return labels


class StructuredPoseLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        spec = cfg.MODEL.STRUCTURED
        self.size = tuple(cfg.MODEL.IMAGE_SIZE)
        self.split = spec.SIMCC_SPLIT
        self.sigma = spec.SIMCC_SIGMA
        self.beta = spec.SIMCC_BETA
        self.label_beta = spec.SIMCC_LABEL_BETA
        self.local_weight = spec.LOCAL_WEIGHT
        self.struct_weight = spec.STRUCT_WEIGHT if spec.VARIANT != 'local' else 0.
        self.smooth_beta = spec.SMOOTH_L1_BETA
        self.balancer = AdaptiveAuxiliaryBalance(spec)
        self.register_buffer('pairs', torch.triu_indices(4, 4, offset=1), persistent=False)

    def counts(self, target, weight):
        valid = coordinate_mask(target, weight, self.size)
        n = valid.sum(-1)
        # Coordinate and pair losses count both signed x/y components.
        return torch.stack((n.sum(), 2 * n.sum(), (n * (n - 1)).sum()))

    def loss_terms(self, output, target, weight):
        valid = coordinate_mask(target, weight, self.size)
        target = torch.where(valid.unsqueeze(-1), target.float(), 0.)
        labels = gaussian_simcc(target, valid, self.size, self.split, self.sigma)
        final = output['simcc_x'].new_zeros((), dtype=torch.float32)
        for key, label in zip(('simcc_x', 'simcc_y'), labels):
            pred = F.log_softmax(output[key].float() * self.beta, dim=-1)
            label = F.softmax(label * self.label_beta, dim=-1)
            per_joint = F.kl_div(pred, label, reduction='none').mean(-1)
            final = final + torch.where(valid, per_joint, 0.).sum()
        local = final.new_zeros(())
        structural = final.new_zeros(())
        normalized = target / target.new_tensor(self.size)
        if 'local_xy' in output:
            difference = F.smooth_l1_loss(output['local_xy'].float(), normalized,
                                          reduction='none', beta=self.smooth_beta)
            local = torch.where(valid.unsqueeze(-1), difference, 0.).sum()
        if 'global_xy' in output:
            left, right = self.pairs.to(target.device)
            valid_pairs = valid[:, left] & valid[:, right]
            points = output['global_xy'].float()
            pred_delta = points[:, right] - points[:, left]
            true_delta = normalized[:, right] - normalized[:, left]
            difference = F.smooth_l1_loss(pred_delta, true_delta, reduction='none',
                                          beta=self.smooth_beta)
            structural = torch.where(valid_pairs.unsqueeze(-1), difference, 0.).sum()
        return torch.stack((final, local, structural))

    def weighted(self, terms, counts, weights=None):
        components = terms / counts.to(terms).clamp_min(1)
        local, structural = self.balancer.weights if weights is None else weights
        total = components[0] + local * components[1] + structural * components[2]
        return total, components

    def forward(self, output, target, target_weight, meta=None):
        return self.weighted(self.loss_terms(output, target, target_weight),
                             self.counts(target, target_weight))[0]


@torch.no_grad()
def decode_simcc(output, split=2.0):
    """Standard argmax decoder with raw minimum of axis maxima (not calibrated)."""
    mx, x = output['simcc_x'].float().max(-1)
    my, y = output['simcc_y'].float().max(-1)
    scores = torch.minimum(mx, my)
    xy = torch.stack((x, y), dim=-1).float()
    # Match the pinned SimCC codec's non-positive-maximum sentinel.
    xy = torch.where((scores > 0).unsqueeze(-1), xy, -1.)
    return xy / split, scores


def average_simcc_flip(first, flipped, flip_indices):
    return {'simcc_x': (first['simcc_x'] + flipped['simcc_x'][:, flip_indices].flip(-1)) * 0.5,
            'simcc_y': (first['simcc_y'] + flipped['simcc_y'][:, flip_indices]) * 0.5}


def coordinates_to_source(xy, center, scale, image_size, bbox_offset=None):
    """Use the exact original inverse affine, without heatmap quantization."""
    coords = xy.detach().float().cpu().numpy()
    preds = np.empty_like(coords)
    for i in range(len(coords)):
        preds[i] = transform_preds(coords[i], np.asarray(center[i]),
                                   np.asarray(scale[i]), image_size)
    if bbox_offset is not None:
        preds += np.asarray(bbox_offset)[:, None, :]
    return preds
