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
    assert c.counts(target, weights).tolist() == [4, 4, 2]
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
