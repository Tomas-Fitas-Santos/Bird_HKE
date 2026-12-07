"""Sampled annotation/crop audit without full image-path indexing or training."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config.default import _C, update_config
from dataset.birdgaze import BirdGazeDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--root', default=None)
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError('--samples must be positive')
    cfg = _C.clone()
    opts = ['DATASET.ROOT', args.root] if args.root else []
    update_config(cfg, SimpleNamespace(cfg=args.cfg, opts=opts, modelDir='', logDir=''))
    if cfg.MODEL.TARGET_TYPE != 'simcc':
        raise ValueError('Use a structured SimCC configuration')
    params = dict(sample_count=args.samples, sample_seed=args.seed)
    plain = BirdGazeDataset(cfg, cfg.DATASET.ROOT, cfg.DATASET.TRAIN_SET, False, **params)
    augmented = BirdGazeDataset(cfg, cfg.DATASET.ROOT, cfg.DATASET.TRAIN_SET, True, **params)
    random.seed(args.seed)
    np.random.seed(args.seed)
    summary = defaultdict(lambda: {'images': 0, 'raw_hist': [0]*5,
        'plain_hist': [0]*5, 'augmented_hist': [0]*5,
        'raw_to_plain_lost': 0, 'raw_to_augmented_lost': 0,
        'raw_positive_plain_zero': 0, 'plain_positive_augmented_zero': 0,
        'read_errors': 0})
    examples = []
    for i, record in enumerate(plain.db):
        source = record.get('source', 'unknown')
        raw = int((record['joints_3d_valid'][:,0] > 0).sum())
        rows = [summary['ALL'], summary[source]]
        for row in rows:
            row['images'] += 1
            row['raw_hist'][raw] += 1
        try:
            if record['image'] != augmented.db[i]['image']:
                raise RuntimeError('Sample order mismatch')
            _, _, w0, _ = plain[i]
            _, _, w1, _ = augmented[i]
            n0, n1 = int((w0[:,0] > 0).sum()), int((w1[:,0] > 0).sum())
        except (ValueError, OSError) as exc:
            for row in rows:
                row['read_errors'] += 1
            if len(examples) < 20:
                examples.append({'image': record['image'], 'error': str(exc)})
            continue
        for row in rows:
            row['plain_hist'][n0] += 1
            row['augmented_hist'][n1] += 1
            row['raw_to_plain_lost'] += max(0, raw - n0)
            row['raw_to_augmented_lost'] += max(0, raw - n1)
            row['raw_positive_plain_zero'] += int(raw > 0 and n0 == 0)
            row['plain_positive_augmented_zero'] += int(n0 > 0 and n1 == 0)
        if (raw > 0 and n0 == 0 or n0 > 0 and n1 == 0) and len(examples) < 20:
            examples.append({'image': record['image'], 'source': source,
                'raw': raw, 'plain': n0, 'augmented': n1})
    print(json.dumps({'sample_seed': args.seed, 'requested': args.samples,
                      'actual': len(plain), 'histogram_bins': [0,1,2,3,4],
                      'sources': dict(summary), 'examples': examples}, indent=2))


if __name__ == '__main__':
    main()
