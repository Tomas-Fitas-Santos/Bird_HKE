"""One-time promotion of completed YOLO corrections into standard annot/.

Run with no training or annotation correction process using the FD dataset.
No model inference, image I/O, changes to splits or changes to pose labels.
Original JSONs are backed up; interrupted promotion can safely be resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import os

REPO = Path(__file__).resolve().parents[2]
GEOMETRY = {'bbox', 'center', 'scale'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_nabirds(name):
    parts = str(name).replace('\\', '/').strip('/').split('/')
    return (any(p.lower().replace(' ', '_') in ('nabirds','na_birds') for p in parts)
            or (len(parts) > 1 and parts[0].isdigit()))


def validate(old_file, new_file):
    old = json.loads(old_file.read_text(encoding='utf-8'))
    new = json.loads(new_file.read_text(encoding='utf-8'))
    if not isinstance(old, list) or not isinstance(new, list) or not old or len(old) != len(new):
        raise ValueError(f'Annotation count mismatch: {new_file}')
    count = 0
    for a, b in zip(old, new):
        if not is_nabirds(a['image']):
            if a != b:
                raise ValueError(f'Non-NABirds record changed: {a["image"]}')
        else:
            if {k:v for k,v in a.items() if k not in GEOMETRY} != {
                    k:v for k,v in b.items() if k not in GEOMETRY}:
                raise ValueError(f'Pose labels or record order changed: {a["image"]}')
            box = b.get('bbox', [])
            if (len(box) != 4 or not all(math.isfinite(float(x)) for x in box)
                    or box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError(f'Invalid YOLO box: {a["image"]}')
            x1,y1,x2,y2 = box
            center, scale = [(x1+x2)/2,(y1+y2)/2], max(x2-x1,y2-y1)/200.
            if (len(b['center']) != 2 or not all(math.isclose(x,y,abs_tol=1e-8)
                    for x,y in zip(center,b['center']))
                    or not math.isclose(scale,b['scale'],abs_tol=1e-8)):
                raise ValueError(f'Inconsistent crop geometry: {a["image"]}')
            count += 1
        if not math.isfinite(float(b['scale'])) or float(b['scale']) <= 0:
            raise ValueError(f'Invalid scale: {b["image"]}')
    return len(old), count


def atomic_copy(src, dst):
    temp = dst.with_name(dst.name + '.promote.tmp')
    shutil.copy2(src, temp)
    os.replace(temp, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO/'BirdGaze_v2')
    args = parser.parse_args()
    root = args.root.resolve()
    dataset = root/'birdgaze_full_dataset'
    if not dataset.is_dir():
        dataset = root/'BirdGaze_Full_Dataset'
    original = dataset/'annot'
    candidate = dataset/'annot_yolo_nabirds'
    backup = dataset/'annot_backup_before_yolo'
    if original.resolve() == candidate.resolve() or original.resolve() == backup.resolve():
        raise ValueError('Original, candidate and backup must be distinct directories')
    report = json.loads((root/'.yolo_crop_audit/summary.json').read_text(encoding='utf-8'))
    if report.get('pilot'):
        raise ValueError('A complete correction report is required')
    files = [original/(name+'.json') for name in ('train','val','calibration','test')
             if (original/(name+'.json')).is_file()]
    if not all((original/(name+'.json')).is_file() for name in ('train','val')):
        raise FileNotFoundError('FD train.json and val.json required')
    jobs = []
    # Preflight every split before modifying anything.
    for src in files:
        new = candidate/src.name
        saved = backup/src.name
        entry = report['splits']['FD/'+src.name]
        old_sha = entry['source_sha256']
        new_sha = entry['candidate_sha256']
        if digest(new) != new_sha:
            raise ValueError(f'Corrected file hash mismatch: {new}')
        current_sha = digest(src)
        if saved.exists() and digest(saved) != old_sha:
            raise ValueError(f'Backup hash mismatch: {saved}')
        if current_sha == old_sha:
            before = src
        elif current_sha == new_sha and saved.exists():
            before = saved
        else:
            raise ValueError(f'Original changed since correction: {src}')
        total, count = validate(before,new)
        print(f'PASS {src.name}: {total} records, {count} corrected NABirds; labels and order preserved.',flush=True)
        print(f'  Detected: {entry.get("detected",0)}, low confidence: {entry.get("low_confidence",0)}, '
              f'full-image fallback: {entry.get("full_image_fallback",0)}, '
              f'zero affine targets: {entry.get("all_landmarks_lost_after",0)}',flush=True)
        jobs.append((src,new,saved,old_sha,new_sha))
    backup.mkdir(parents=True, exist_ok=True)
    # Back up all splits before replacing any of them.
    for src,new,saved,old_sha,new_sha in jobs:
        if not saved.exists():
            atomic_copy(src,saved)
        if digest(saved) != old_sha:
            raise ValueError(f'Failed to preserve original: {saved}')
    for src,new,saved,old_sha,new_sha in jobs:
        if digest(src) != new_sha:
            atomic_copy(new,src)
        if digest(src) != new_sha:
            raise ValueError(f'Promotion failed: {src}')
    print(f'FD annotations ready: {original}',flush=True)
    print(f'Original backup: {backup}',flush=True)
    print('No further YOLO inference required. OS and CS are unchanged.',flush=True)


if __name__ == '__main__':
    main()
