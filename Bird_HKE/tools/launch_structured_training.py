"""Run a queue of definitive structured training jobs on one visible GPU.

Checks the canonical annotations before training each scenario, preserves
all historical checkpoints, and lets the existing train.py resume strictly.
Run one instance per free GPU. No additional training or pilot experiments.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from model_paths import STRUCTURED_CONFIG_STEMS, run_directory
SCENARIOS = {'FD': 'birdgaze_full_dataset', 'OS': 'birdgaze_original_subset',
             'CS': 'birdgaze_corrected_subset'}


def validate_annotations(root, scenario):
    dataset = root / SCENARIOS[scenario]
    for split in ('train', 'val'):
        path = dataset / 'annot' / (split + '.json')
        if not path.is_file():
            raise FileNotFoundError(path)
        records = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(records, list) or not records:
            raise ValueError(f'Empty or invalid annotation split: {path}')
        for record in records:
            scale = float(record['scale'])
            center = record['center']
            if (not math.isfinite(scale) or scale <= 0 or len(center) != 2
                    or not all(math.isfinite(float(x)) for x in center)):
                raise ValueError(f'Invalid crop geometry in {path}: {record["image"]}')
        print(f'PASS {scenario}/{split}: {len(records)} records; valid crop scales and centres.', flush=True)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True, help='GPU index visible to this process')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--val-batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--data-root', type=Path, default=REPO/'BirdGaze_v2')
    parser.add_argument('--cache-root', type=Path, default=None)
    parser.add_argument('--jobs', nargs='+', choices=sorted(STRUCTURED_CONFIG_STEMS), required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.batch < 1 or 64 % args.batch or args.val_batch < 1 or args.workers < 0:
        raise ValueError('Training batch must divide 64; validation batch positive; workers nonnegative')
    root = args.data_root.resolve()
    checked = {}
    for job in dict.fromkeys(args.jobs):
        scenario = job.rsplit('_',1)[1]
        if scenario not in checked:
            checked[scenario] = validate_annotations(root,scenario)
        if args.check_only:
            continue
        model = STRUCTURED_CONFIG_STEMS[job]
        run = run_directory(model,scenario)
        if (run/'final_model.pth').is_file():
            print(f'SKIP completed run {job}: {run}',flush=True)
            continue
        cmd = [sys.executable,'-u',str(REPO/'Bird_HKE/tools/train.py'),
               '--cfg',str(REPO/'Bird_HKE/experiments/Structured'/f'{job}.yaml'),
               'GPUS',f'[{args.gpu}]','DATASET.ROOT',str(checked[scenario]),
               'TRAIN.BATCH_SIZE_PER_GPU',str(args.batch),
               'TEST.BATCH_SIZE_PER_GPU',str(args.val_batch),'WORKERS',str(args.workers)]
        if args.workers == 0:
            cmd += ['DATALOADER.PERSISTENT_WORKERS','False']
        if args.cache_root is not None:
            cmd += ['CACHE.ROOT',str(args.cache_root.expanduser().resolve())]
        print(f'\n=== Starting {job} on GPU {args.gpu} ===',flush=True)
        print(f'Checkpoints: {run}',flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
        print(f'=== Finished {job} ===',flush=True)


if __name__ == '__main__':
    main()
