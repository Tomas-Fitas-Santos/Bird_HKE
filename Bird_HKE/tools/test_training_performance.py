"""CPU smoke tests; run from repo root: python -m pytest Bird_HKE/tools/test_training_performance.py."""
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core.evaluate import accuracy
from lib.utilities.training_performance import (
    EpochSeededDataset, ParameterEMA, accumulation_sample_weight, gpu_heatmap_accuracy,
)
from lib.utilities.image_cache import FLAGS, prepare_image_cache


def test_gpu_accuracy_matches_legacy():
    generator = torch.Generator().manual_seed(7)
    pred = torch.randn(4, 4, 16, 20, generator=generator)
    target = torch.randn(4, 4, 16, 20, generator=generator)
    target[0, 0].zero_()
    pred[1, 1].fill_(-1)
    target[2, 2] = pred[2, 2]
    _, avg, cnt, _ = accuracy(pred.numpy(), target.numpy())
    score, count = gpu_heatmap_accuracy(pred, target)
    assert int(count) == cnt
    assert abs(float(score / count.clamp_min(1)) - avg) < 1e-6


def test_partial_accumulation():
    loader = DataLoader(list(range(70)), batch_size=16)
    weights = [accumulation_sample_weight(loader, i, 4, len(batch))
               for i, batch in enumerate(loader)]
    assert weights == [0.25, 0.25, 0.25, 0.25, 1.0]
    loader = DataLoader(list(range(55)), batch_size=16)
    weights = [accumulation_sample_weight(loader, i, 4, len(batch))
               for i, batch in enumerate(loader)]
    assert abs(sum(weights) - 1) < 1e-10
    assert weights[-1] == 7 / 55


class RandomDataset(Dataset):
    def __len__(self):
        return 12
    def __getitem__(self, index):
        return torch.tensor([index, random.random(), np.random.rand(), torch.rand(()).item()])


def test_persistent_worker_resume():
    def loader(dataset, generator):
        return DataLoader(dataset, batch_size=3, num_workers=2, persistent_workers=True,
                          sampler=RandomSampler(dataset, generator=generator),
                          generator=torch.Generator().manual_seed(99))
    ds = EpochSeededDataset(RandomDataset(), 2026)
    gen = torch.Generator().manual_seed(2026)
    first = loader(ds, gen)
    ds.set_epoch(0)
    initial = torch.cat(list(first))
    state = gen.get_state()
    ds.set_epoch(1)
    expected = torch.cat(list(first))
    del first
    other = EpochSeededDataset(RandomDataset(), 2026)
    other.set_epoch(1)
    gen2 = torch.Generator()
    gen2.set_state(state)
    second = loader(other, gen2)
    assert torch.equal(expected, torch.cat(list(second)))
    assert not torch.equal(initial[:, 1:].sort(dim=0).values, expected[:, 1:].sort(dim=0).values)
    del second


def test_ema_updates_and_restore():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    ema = ParameterEMA(model, 0.5)
    before = ema.weights()['0.weight'].clone()
    with torch.no_grad():
        model[0].weight.add_(2)
        model[1].running_mean.fill_(5)
    ema.update(model)
    assert torch.allclose(ema.weights()['0.weight'], before + 1)
    assert torch.equal(ema.weights()['1.running_mean'], model[1].running_mean)
    restored = ParameterEMA(model, 0.5)
    restored.load_state_dict(ema.state_dict())
    assert restored.updates == 1
    assert torch.equal(restored.weights()['0.weight'], ema.weights()['0.weight'])


def test_cache_exact_and_reusable(tmp_path):
    source = tmp_path / 'sample.jpg'
    pixels = np.random.default_rng(42).integers(0, 256, (21, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(source), pixels)
    dataset = SimpleNamespace(data_format='jpg', db=[{'image': str(source)}])
    for mode in ('jpeg', 'decoded'):
        cfg = SimpleNamespace(ROOT=str(tmp_path / mode), MODE=mode,
                              MAX_GB=0.01, VERIFY_INTEGRITY=True)
        cache, report = prepare_image_cache(cfg, [dataset, dataset])
        assert report['built'] == report['cached'] == 1
        assert np.array_equal(cache.read(source), cv2.imread(str(source), FLAGS))
        cache, report = prepare_image_cache(cfg, [dataset])
        assert report['reused'] == 1
        assert np.array_equal(cache.read(source), cv2.imread(str(source), FLAGS))
