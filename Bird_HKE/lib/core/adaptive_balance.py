"""Token-gradient adaptation inspired by MetaBalance Strategy C.

Scalar auxiliary weighting, not the original layer-wise optimizer.
Measurements use effective-group denominators and stop at the tokens.
"""
import math
import torch


class AdaptiveAuxiliaryBalance:
    def __init__(self, spec):
        self.enabled = bool(spec.BALANCE.ENABLED)
        self.interval = int(spec.BALANCE.INTERVAL)
        self.decay = float(spec.BALANCE.EMA_DECAY)
        self.relaxation = float(spec.BALANCE.RELAXATION)
        self.minimum = float(spec.BALANCE.MIN_WEIGHT)
        self.maximum = float(spec.BALANCE.MAX_WEIGHT)
        self.eps = float(spec.BALANCE.EPS)
        self.base = [float(spec.LOCAL_WEIGHT),
                     float(spec.STRUCT_WEIGHT) if spec.VARIANT != 'local' else 0.]
        if not (self.interval >= 1 and 0 <= self.decay < 1 and
                0 <= self.relaxation <= 1 and 0 < self.minimum <= self.maximum and
                self.eps > 0 and all(math.isfinite(x) for x in
                    [self.decay, self.relaxation, self.minimum, self.maximum,
                     self.eps, *self.base]) and all(x >= 0 for x in self.base)):
            raise ValueError('Invalid adaptive auxiliary balance settings')
        if self.enabled and any(x != 0 and not self.minimum <= x <= self.maximum for x in self.base):
            raise ValueError('Nominal auxiliary weights must be within balancing bounds or zero')
        self.weights = self.base.copy()
        self.stats = [None, None]
        self.updates = 0

    def due(self, branch, support):
        return (self.enabled and self.base[branch] > 0 and support > 0 and
                (self.stats[branch] is None or self.updates % self.interval == 0))

    def observe(self, branch, primary, auxiliary, cosine):
        if not self.enabled or self.base[branch] == 0:
            return False
        if not all(math.isfinite(x) for x in (primary, auxiliary, cosine)):
            raise FloatingPointError('Non-finite token-gradient balancing statistic')
        if primary < 0 or auxiliary < 0:
            raise ValueError('Gradient norms must be nonnegative')
        if auxiliary <= self.eps:
            return False
        prev = self.stats[branch]
        p, a = primary, auxiliary
        if prev is not None:
            p = self.decay * prev['primary_ema'] + (1 - self.decay) * p
            a = self.decay * prev['auxiliary_ema'] + (1 - self.decay) * a
        w = (1 - self.relaxation) * self.base[branch] + self.relaxation * p / (a + self.eps)
        self.weights[branch] = min(self.maximum, max(self.minimum, w))
        self.stats[branch] = {'primary_ema': p, 'auxiliary_ema': a,
                              'primary': primary, 'auxiliary': auxiliary,
                              'cosine': cosine, 'at_update': self.updates,
                              'observations': 1 if prev is None else prev['observations'] + 1}
        return True

    def step(self):
        self.updates += 1

    def settings(self):
        return {'enabled': self.enabled, 'interval': self.interval, 'decay': self.decay,
                'relaxation': self.relaxation, 'minimum': self.minimum,
                'maximum': self.maximum, 'eps': self.eps, 'base': self.base.copy()}

    def state_dict(self):
        return {'version': 1, 'updates': self.updates, 'weights': self.weights.copy(),
                'stats': [None if s is None else s.copy() for s in self.stats],
                'settings': self.settings()}

    def load_state_dict(self, state):
        if state['version'] != 1 or state['settings'] != self.settings():
            raise RuntimeError('Incompatible adaptive auxiliary balancing checkpoint')
        weights, stats, updates = state['weights'], state['stats'], state['updates']
        if len(weights) != 2 or len(stats) != 2 or not isinstance(updates, int) or updates < 0:
            raise RuntimeError('Invalid auxiliary balancing checkpoint')
        for i, (w, s) in enumerate(zip(weights, stats)):
            if not math.isfinite(w) or w < 0 or (self.base[i] == 0 and w != 0):
                raise RuntimeError('Invalid restored auxiliary coefficient')
            if self.enabled and self.base[i] > 0 and not self.minimum <= w <= self.maximum:
                raise RuntimeError('Restored auxiliary coefficient outside configured bounds')
            if s is not None:
                if not all(math.isfinite(s[k]) for k in ('primary_ema', 'auxiliary_ema',
                                                       'primary', 'auxiliary', 'cosine')):
                    raise RuntimeError('Non-finite restored balancing statistics')
                if s['observations'] < 1 or not 0 <= s['at_update'] < updates:
                    raise RuntimeError('Invalid restored balancing update counter')
        self.weights = list(weights)
        self.stats = [None if s is None else s.copy() for s in stats]
        self.updates = updates


def token_gradient_statistics(components, tokens, branches, eps):
    """Stop separate reverse passes at original token tensors, not backbones."""
    if not branches:
        return {}
    probes = tuple(tokens[b] for b in branches)
    primary = torch.autograd.grad(components[0], probes, retain_graph=True)
    stats = []
    for branch, token, gf in zip(branches, probes, primary):
        ga, = torch.autograd.grad(components[branch + 1], token, retain_graph=True)
        gf, ga = gf.detach().float().reshape(-1), ga.detach().float().reshape(-1)
        p, a = torch.linalg.vector_norm(gf), torch.linalg.vector_norm(ga)
        cosine = torch.dot(gf, ga) / (p * a).clamp_min(eps * eps)
        stats.append(torch.stack((p, a, cosine.clamp(-1, 1))))
    return dict(zip(branches, torch.stack(stats).cpu().tolist()))
