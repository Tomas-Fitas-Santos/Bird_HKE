"""CPU tests for the structured head, masking, reductions and codec."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.structured_pose import StructuredHead
from lib.core.structured_loss import (StructuredPoseLoss, average_simcc_flip,
                                      decode_simcc, gaussian_simcc, coordinates_to_source)
from lib.config.default import _C
from model_paths import resolve_config_path


def criterion(variant='cg'):
    cfg = _C.clone()
    cfg.MODEL.STRUCTURED.VARIANT = variant
    return StructuredPoseLoss(cfg)


def test_head_shapes_and_gradients():
    head = StructuredHead(8, (4, 4), 12, (2, 2))
    local = torch.randn(2, 8, 4, 4, requires_grad=True)
    context = torch.randn(2, 12, 2, 2, requires_grad=True)
    output = head(local, context)
    assert output['simcc_x'].shape == output['simcc_y'].shape == (2, 4, 512)
    assert output['local_xy'].shape == output['global_xy'].shape == (2, 4, 2)
    assert sum(p.numel() for p in head.local_aux.parameters()) == 514
    assert sum(p.numel() for p in head.global_aux.parameters()) == 512
    target = torch.rand(2, 4, 2) * 255
    loss = criterion()(output, target, torch.ones(2, 4, 1))
    loss.backward()
    assert torch.isfinite(local.grad).all() and local.grad.abs().sum() > 0
    assert torch.isfinite(context.grad).all() and context.grad.abs().sum() > 0
    head.eval()
    assert set(head(local, context)) == {'simcc_x', 'simcc_y'}
    baseline = StructuredHead(8, (4, 4), None, None)
    assert 'global_xy' not in baseline(local)


def test_missing_outside_and_pairs():
    c = criterion()
    target = torch.tensor([[[20., 30.], [50., 70.], [float('nan'), 0.], [256., 4.]]])
    weights = torch.ones(1, 4, 1)
    assert c.counts(target, weights).tolist() == [2, 4, 2]
    output = {'simcc_x': torch.randn(1, 4, 512, requires_grad=True),
              'simcc_y': torch.randn(1, 4, 512, requires_grad=True),
              'local_xy': torch.randn(1, 4, 2, requires_grad=True),
              'global_xy': torch.randn(1, 4, 2, requires_grad=True)}
    loss = c(output, target, weights)
    assert torch.isfinite(loss)
    loss.backward()
    for value in output.values():
        assert value.grad[:, 2:].abs().sum() == 0
    all_missing = c(output, target, torch.zeros_like(weights))
    assert all_missing.item() == 0


def test_structural_translation_invariance_and_sign():
    c = criterion()
    target = torch.tensor([[[32., 48.], [96., 48.], [64., 96.], [120., 104.]]])
    weights = torch.ones(1, 4, 1)
    out = {'simcc_x': torch.zeros(1, 4, 512), 'simcc_y': torch.zeros(1, 4, 512),
           'local_xy': target / 256, 'global_xy': target / 256 + 3.}
    terms = c.loss_terms(out, target, weights)
    assert terms[1] == 0 and terms[2] < 1e-10
    out['global_xy'] = -target / 256
    assert c.loss_terms(out, target, weights)[2] > 0


def test_effective_group_reduction():
    c = criterion()
    target = torch.rand(5, 4, 2) * 255
    weights = torch.ones(5, 4, 1)
    weights[1, 2:] = 0
    weights[3:] = 0
    output = {'simcc_x': torch.randn(5, 4, 512), 'simcc_y': torch.randn(5, 4, 512),
              'local_xy': torch.randn(5, 4, 2), 'global_xy': torch.randn(5, 4, 2)}
    counts = c.counts(target, weights)
    whole = c(output, target, weights)
    parts = sum(c.weighted(c.loss_terms({k:v[s] for k,v in output.items()},
                                        target[s], weights[s]), counts)[0]
                for s in (slice(0, 2), slice(2, 5)))
    assert torch.allclose(whole, parts, atol=1e-6)


def test_simcc_target_and_flip_decode():
    xy = torch.tensor([[[12.5, 4.], [100., 110.], [44., 22.], [80., 50.]]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    x, y = gaussian_simcc(xy, valid, (256,256), 2., 5.66)
    out = {'simcc_x': x, 'simcc_y': y}
    decoded, score = decode_simcc(out)
    assert torch.equal(decoded, xy)
    assert torch.equal(score, torch.ones_like(score))
    flip_indices = [0,2,1,3]
    flipped = {'simcc_x': x[:, flip_indices].flip(-1), 'simcc_y': y[:, flip_indices]}
    avg = average_simcc_flip(out, flipped, flip_indices)
    assert torch.equal(avg['simcc_x'], x) and torch.equal(avg['simcc_y'], y)
    source = coordinates_to_source(decoded, [[128,128]], [[1.28,1.28]], (256,256))
    assert torch.allclose(torch.from_numpy(source), xy, atol=1e-4)


def test_structured_paths(tmp_path, monkeypatch):
    monkeypatch.setenv('BIRD_HKE_TRAINED_MODELS_ROOT', str(tmp_path))
    result = resolve_config_path(
        'Bird_HKE/trained_models/HR-Mamba-CG-Structured/FD/seed_2026/model_best.pth',
        seed=2027)
    assert Path(result) == tmp_path / 'HR-Mamba-CG-Structured/FD/seed_2027/model_best.pth'


def test_smoke_configuration_overrides():
    # Exercise the actual smoke configuration path before any CUDA work.
    from tools.smoke_structured import build_smoke_config
    config_path = Path(__file__).resolve().parents[1] / 'experiments/Structured/cg_FD.yaml'
    args = SimpleNamespace(cfg=str(config_path), gpu=0, workers=4,
                           batch=16, val_batch=32, precision='bf16',
                           no_ema=False, root=None)
    cfg = build_smoke_config(args)
    assert cfg.EMA.ENABLED is True
    assert cfg.DATALOADER.PERSISTENT_WORKERS is True
    assert cfg.CACHE.MODE == 'off'
    assert cfg.TRAIN.BATCH_SIZE_PER_GPU == 16
    assert cfg.TEST.BATCH_SIZE_PER_GPU == 32
    args.no_ema = True
    args.workers = 0
    args.precision = 'fp32'
    cfg = build_smoke_config(args)
    assert cfg.EMA.ENABLED is False
    assert cfg.DATALOADER.PERSISTENT_WORKERS is False
    assert cfg.PERFORMANCE.AMP_DTYPE == 'fp32'


def adaptive_criterion(variant='cg'):
    cfg = _C.clone()
    cfg.MODEL.STRUCTURED.VARIANT = variant
    cfg.MODEL.STRUCTURED.BALANCE.ENABLED = True
    return cfg, StructuredPoseLoss(cfg)


def test_balance_both_directions_and_resume():
    _, c = adaptive_criterion()
    b = c.balancer
    assert b.due(0, 1) and not b.due(1, 0)
    assert b.observe(0, 1., 8., -.2)
    assert b.observe(1, 1., .2, .5)
    assert abs(b.weights[0] - .3) < 1e-7
    assert abs(b.weights[1] - 4.2) < 1e-6
    old = b.state_dict()
    assert not b.observe(1, 1., 0., 0.)
    assert old == b.state_dict()
    b.step()
    assert not b.due(0, 1)
    _, c2 = adaptive_criterion()
    c2.balancer.load_state_dict(b.state_dict())
    assert c2.balancer.state_dict() == b.state_dict()
    for _ in range(9):
        b.step()
        c2.balancer.step()
    assert b.due(0, 1)
    b.observe(0, 2., 4., .1)
    c2.balancer.observe(0, 2., 4., .1)
    assert b.state_dict() == c2.balancer.state_dict()
    _, baseline = adaptive_criterion('local')
    assert not baseline.balancer.due(1, 12) and baseline.balancer.weights[1] == 0.


def test_token_probe_stops_before_backbone():
    from lib.core.adaptive_balance import token_gradient_statistics
    _, c = adaptive_criterion()
    head = StructuredHead(8, (4, 4), 12, (2, 2))
    local = torch.randn(2, 8, 4, 4, requires_grad=True)
    global_feature = torch.randn(2, 12, 2, 2, requires_grad=True)
    output = head(local, global_feature, return_tokens=True)
    target = torch.rand(2, 4, 2) * 255
    weights = torch.ones(2, 4, 1)
    counts = c.counts(target, weights)
    terms = c.loss_terms(output, target, weights)
    observations = token_gradient_statistics(terms / counts,
        {0: output['local_tokens'], 1: output['global_tokens']}, [0, 1], 1e-8)
    assert all(p > 0 and a > 0 and -1 <= cos <= 1 for p, a, cos in observations.values())
    assert local.grad is None and global_feature.grad is None
    assert all(p.grad is None for p in head.parameters())
    for i, values in observations.items():
        c.balancer.observe(i, *values)
    c.weighted(terms, counts)[0].backward()
    assert local.grad.norm() > 0 and global_feature.grad.norm() > 0
    head.eval()
    assert set(head(local, global_feature, return_tokens=True)) == {'simcc_x', 'simcc_y'}


def test_valid_only_normalization_and_fixed_ablation():
    _, c = adaptive_criterion()
    xy = torch.rand(1, 4, 2) * 255
    mask = torch.ones(1, 4, 1)
    output = {'simcc_x': torch.randn(1, 4, 512), 'simcc_y': torch.randn(1, 4, 512),
              'local_xy': torch.randn(1, 4, 2), 'global_xy': torch.randn(1, 4, 2)}
    extended = {k: v.repeat(2, 1, 1) for k,v in output.items()}
    xy2 = xy.repeat(2, 1, 1)
    mask2 = torch.cat([mask, torch.zeros_like(mask)])
    assert torch.allclose(c(output, xy, mask), c(extended, xy2, mask2))
    cfg = _C.clone()
    cfg.MODEL.STRUCTURED.VARIANT = 'cg'
    cfg.MODEL.STRUCTURED.LOCAL_WEIGHT = 0.
    cfg.MODEL.STRUCTURED.STRUCT_WEIGHT = 0.
    cfg.MODEL.STRUCTURED.BALANCE.ENABLED = True
    ablated = StructuredPoseLoss(cfg)
    assert ablated.balancer.weights == [0., 0.]
    assert not ablated.balancer.due(0, 8) and not ablated.balancer.due(1, 12)


def test_training_skip_and_group_balance():
    from lib.core.structured_training import train_structured
    from lib.utilities.training_performance import ParameterEMA
    cfg, c = adaptive_criterion()
    cfg.PERFORMANCE.AMP_DTYPE = 'fp32'
    cfg.TRAIN.CLIP_GRAD_NORM = 1.
    cfg.PERFORMANCE.SET_TO_NONE = True
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Conv2d(3, 8, 1)
            self.head = StructuredHead(8, (4,4), 8, (4,4))
        def forward(self, x, return_tokens=False):
            x = self.stem(x)
            return self.head(x, x, return_tokens=return_tokens)
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    ema = ParameterEMA(model, .9)
    def batch(valid):
        x = torch.randn(2, 3, 4, 4)
        y = torch.rand(2, 4, 2) * 255
        w = torch.zeros(2,4,1)
        w[:, :valid] = 1
        return x, y, w, {}
    before = {k: v.clone() for k,v in model.state_dict().items()}
    train_structured(cfg, [batch(0), batch(0)], model, c, optimizer, 0, 2, ema)
    assert c.balancer.updates == ema.updates == 0 and not optimizer.state
    assert all(torch.equal(before[k], v) for k,v in model.state_dict().items())
    train_structured(cfg, [batch(1), batch(3)], model, c, optimizer, 0, 2, ema)
    assert c.balancer.updates == ema.updates == 1 and all(s is not None for s in c.balancer.stats)
    assert any(not torch.equal(before[k], v) for k,v in model.state_dict().items())
