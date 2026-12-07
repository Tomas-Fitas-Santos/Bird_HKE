"""Regenerate NABirds crop metadata from the existing frozen bird detector.

Original annotation files and images are never modified. The candidate
annotation directories preserve every record and keypoint/visibility label.
Detector selection never uses ground truth. All raw detections are cached by
image content and detector configuration for reuse across OS, CS and FD.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from model_paths import trained_models_root

SCENARIOS = {'FD': 'birdgaze_full_dataset', 'OS': 'birdgaze_original_subset',
             'CS': 'birdgaze_corrected_subset'}
PAD = 1.25
PIXEL_STD = 200.
DETECT_CONF = .01
HIGH_CONF = .4
ACCEPT_CONF = .1


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_nabirds(name):
    parts = str(name).replace('\\', '/').strip('/').split('/')
    first = parts[0]
    return (any(p.lower().replace(' ', '_') in ('nabirds', 'na_birds') for p in parts)
            or (len(parts) > 1 and first.isdigit()))


def read_image(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8),
                        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Could not decode {path}')
    return digest, image


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    temp.replace(path)


def clip_box(box, w, h):
    if len(box) != 4 or not all(math.isfinite(float(x)) for x in box):
        return None
    x1, y1, x2, y2 = map(float, box)
    result = [max(0, min(w, math.floor(x1))), max(0, min(h, math.floor(y1))),
              max(0, min(w, math.ceil(x2))), max(0, min(h, math.ceil(y2)))]
    return result if result[2] > result[0] and result[3] > result[1] else None


def geometry(box):
    x1, y1, x2, y2 = box
    return [(x1+x2)/2, (y1+y2)/2], max(x2-x1, y2-y1) / PIXEL_STD


def select_detection(detections, w, h):
    """Confidence-only selection; no annotations are passed to this function."""
    valid = []
    for d in detections:
        box = clip_box(d['xyxy'], w, h)
        score = float(d['confidence'])
        if box is not None and math.isfinite(score) and score >= ACCEPT_CONF:
            valid.append((score, box))
    valid.sort(key=lambda x: (-x[0], tuple(x[1])))
    if not valid:
        # Keep the sample rather than silently dropping a hard image or using
        # keypoints to manufacture a box. Explicitly flagged for review.
        return [0,0,w,h], None, 'full_image_fallback', 0
    score, box = valid[0]
    status = 'detected' if score >= HIGH_CONF else 'low_confidence'
    return box, score, status, len(valid)


def valid_points(record):
    xy = np.asarray(record['joints'], dtype=float)[:, :2]
    implicit = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy != 0).any(1)
    if record.get('joints_valid') is not None:
        mask = np.asarray(record['joints_valid'], dtype=float).reshape(-1) > 0
    elif record.get('joints_vis') is not None:
        mask = (np.asarray(record['joints_vis'], dtype=float).reshape(-1) > 0) | implicit
    else:
        mask = implicit
    return xy, mask & np.isfinite(xy).all(1)


def audit_coverage(record, box, center, scale):
    xy, valid = valid_points(record)
    p = xy[valid]
    x1,y1,x2,y2 = box
    box_inside = ((p >= [x1,y1]) & (p < [x2,y2])).all(1)
    def affine_inside(c, s):
        if not math.isfinite(float(s)) or s <= 0 or not np.isfinite(c).all():
            return 0
        q = (p - np.asarray(c)) * (256. / (PAD * PIXEL_STD * s)) + 128.
        return int(((q >= 0) & (q < 256)).all(1).sum())
    return {'valid_landmarks': len(p), 'inside_detector_box': int(box_inside.sum()),
            'inside_padded_affine': affine_inside(center, scale),
            'inside_previous_affine': affine_inside(record['center'], float(record['scale']))}


def resolve_image(root, name):
    rel = Path(str(name).replace('\\', '/'))
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Unsafe image path: {name}')
    p = root / 'images' / rel
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def infer_batch(model, images, settings, device):
    results = model.predict(images, device=device, imgsz=settings['imgsz'],
                            conf=DETECT_CONF, iou=settings['iou'], max_det=settings['max_det'],
                            classes=settings['classes'], rect=False, verbose=False,
                            save=False)
    if len(results) != len(images):
        raise RuntimeError('YOLO result count mismatch')
    outputs = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            outputs.append([])
            continue
        coords = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        outputs.append([{'xyxy': [float(v) for v in b], 'confidence': float(s),
                         'class': int(c)} for b,s,c in zip(coords,scores,classes)
                        if np.isfinite(b).all() and np.isfinite(s)])
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO/'BirdGaze_v2')
    parser.add_argument('--scenarios', nargs='+', choices=list(SCENARIOS),
                        default=['FD','OS','CS'])
    parser.add_argument('--weights', type=Path, default=trained_models_root()/'YOLOv8Bird.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--pilot', type=int, default=0,
                        help='Read-only audit of N sampled NABirds records per requested split; no candidate annotations')
    parser.add_argument('--pilot-split', default='train')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output-annot-dir', default='annot_yolo_nabirds')
    parser.add_argument('--cache-dir', type=Path, default=None)
    class_group = parser.add_mutually_exclusive_group()
    class_group.add_argument('--bird-class', type=int, default=None,
                             help='Explicit bird class ID for a general-purpose detector')
    class_group.add_argument('--all-bird-classes', action='store_true',
                             help='Accept every class in a verified bird-only species detector')
    args = parser.parse_args()
    if args.batch < 1 or args.imgsz < 32 or args.pilot < 0:
        raise ValueError('Invalid batch, imgsz or pilot count')
    if (Path(args.output_annot_dir).name != args.output_annot_dir
            or args.output_annot_dir in ('annot', '.', '..', 'images')):
        raise ValueError('Output must be a separate annotation directory name')
    root = args.root.resolve()
    cache_dir = (args.cache_dir or root/'.yolo_crop_audit').resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.weights.is_file():
        raise FileNotFoundError(f'YOLO weights missing: {args.weights}; use --weights')
    # Preflight all requested splits before loading the model.
    jobs = []
    for scenario in dict.fromkeys(args.scenarios):
        source_root = root/SCENARIOS[scenario]
        annot = source_root/'annot'
        # Only actual pose splits; split_manifest.json and other metadata
        # are not lists of image annotations. Prioritize training and validation.
        split_names = ('train', 'val', 'calibration', 'test')
        files = [annot / (name + '.json') for name in split_names
                 if (annot / (name + '.json')).is_file()]
        if not files:
            raise FileNotFoundError(f'No pose annotation splits in {annot}')
        if not args.pilot:
            for name in ('train', 'val'):
                if not (annot / (name + '.json')).is_file():
                    raise FileNotFoundError(f'Missing required split: {annot / (name + ".json")}')
        if args.pilot:
            files = [p for p in files if p.stem == args.pilot_split]
            if not files:
                raise FileNotFoundError(f'No {args.pilot_split}.json in {annot}')
        for src in files:
            jobs.append((scenario, source_root, src))
    from ultralytics import YOLO, __version__
    import torch
    model = YOLO(str(args.weights))
    names = {int(k): str(v) for k,v in (model.names.items() if isinstance(model.names,dict)
                                        else enumerate(model.names))}
    if args.all_bird_classes:
        classes = sorted(names)
        print(f'Using all {len(classes)} bird-species classes; species identity ignored.', flush=True)
    elif args.bird_class is not None:
        if args.bird_class not in names:
            raise ValueError('Unknown detector class')
        classes = [args.bird_class]
    else:
        classes = [k for k,v in names.items() if v.strip().lower() in ('bird','birds')]
        if not classes:
            raise ValueError(f'No class named bird: {names}. Verify checkpoint and supply --bird-class or --all-bird-classes.')
    settings = {'schema': 1, 'weights_sha256': sha_file(args.weights),
                'ultralytics': __version__, 'torch': torch.__version__,
                'imgsz': args.imgsz, 'conf': DETECT_CONF, 'iou': .7, 'max_det': 100,
                'classes': classes, 'class_names': names, 'rect': False,
                'device': args.device, 'batch': args.batch}
    identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    db = sqlite3.connect(cache_dir/'detections.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS detections (settings TEXT, image_sha TEXT, payload TEXT, PRIMARY KEY(settings,image_sha))')
    report = {'settings': settings, 'selection': {'accept_conf': ACCEPT_CONF,
              'high_conf': HIGH_CONF, 'fallback': 'full_image', 'uses_ground_truth': False},
              'pilot': args.pilot, 'splits': {}}
    pending_outputs = []
    review_path = cache_dir / ('pilot_review.jsonl' if args.pilot else 'review.jsonl')
    review_tmp = review_path.with_suffix('.jsonl.tmp')
    start = time.monotonic()
    with review_tmp.open('w', encoding='utf-8') as review:
        for scenario, source_root, src in jobs:
            records = json.loads(src.read_text(encoding='utf-8'))
            if not isinstance(records,list) or any(not isinstance(r,dict) or 'image' not in r for r in records):
                raise ValueError(f'Unexpected annotation format: {src}')
            indices = [i for i,r in enumerate(records) if is_nabirds(r['image'])]
            if args.pilot and len(indices) > args.pilot:
                rng = np.random.default_rng(args.seed)
                indices = sorted(rng.choice(indices, args.pilot, replace=False).tolist())
            counts = Counter(records=len(records), nabirds_selected=len(indices))
            seen = 0
            print(f'{scenario}/{src.name}: {len(indices)} NABirds records of {len(records)}', flush=True)
            for pos in range(0,len(indices),args.batch):
                items, missing = [], {}
                for i in indices[pos:pos+args.batch]:
                    record = records[i]
                    image_path = resolve_image(source_root, record['image'])
                    digest, image = read_image(image_path)
                    hit = db.execute('SELECT payload FROM detections WHERE settings=? AND image_sha=?',
                                     (identity,digest)).fetchone()
                    detections = json.loads(hit[0]) if hit else None
                    if hit:
                        counts['cache_hits'] += 1
                    elif digest not in missing:
                        missing[digest] = image
                    h,w = image.shape[:2]
                    items.append((i,digest,w,h,detections))
                fresh = {}
                if missing:
                    outputs = infer_batch(model,list(missing.values()),settings,args.device)
                    for digest, detections in zip(missing,outputs):
                        fresh[digest] = detections
                        db.execute('INSERT OR REPLACE INTO detections VALUES (?,?,?)',
                                   (identity,digest,json.dumps(detections,allow_nan=False)))
                    db.commit()
                    counts['inferred_images'] += len(fresh)
                for i,digest,w,h,detections in items:
                    if detections is None:
                        detections = fresh[digest]
                    old = records[i]
                    box, score, status, n = select_detection(detections,w,h)
                    center, scale = geometry(box)
                    coverage = audit_coverage(old,box,center,scale)
                    counts[status] += 1
                    counts['multiple_candidates'] += int(n > 1)
                    counts.update(coverage)
                    counts['all_landmarks_lost_after'] += int(coverage['valid_landmarks'] > 0 and coverage['inside_padded_affine'] == 0)
                    flags = []
                    if status != 'detected':
                        flags.append(status)
                    if n > 1:
                        flags.append('multiple_birds')
                    if coverage['inside_detector_box'] < coverage['valid_landmarks']:
                        flags.append('landmark_outside_detector_box')
                    if coverage['inside_padded_affine'] < coverage['valid_landmarks']:
                        flags.append('landmark_outside_affine')
                    if flags:
                        counts['review_records'] += 1
                        review.write(json.dumps({'scenario':scenario,'split':src.stem,
                            'image':old['image'],'image_sha256':digest,'image_size':[w,h],
                            'previous_center':old['center'],'previous_scale':old['scale'],
                            'bbox':box,'center':center,'scale':scale,'confidence':score,
                            'flags':flags,'coverage':coverage,'detections':detections})+'\n')
                    if not args.pilot:
                        records[i] = {**old, 'bbox':box, 'center':center, 'scale':scale}
                seen += len(items)
                if seen == len(indices) or (seen//500 != (seen-len(items))//500):
                    print(f'  {seen}/{len(indices)} | inferred {counts["inferred_images"]} | '
                          f'cached {counts["cache_hits"]} | review {counts["review_records"]} | '
                          f'elapsed {time.monotonic()-start:.1f}s', flush=True)
            key = scenario+'/'+src.name
            report['splits'][key] = dict(counts)
            report['splits'][key]['source_sha256'] = sha_file(src)
            if not args.pilot:
                dest = source_root/args.output_annot_dir/src.name
                # Stage in memory until every requested source has been processed.
                pending_outputs.append((dest,records,key))
            print(json.dumps({key:report['splits'][key]},indent=2),flush=True)
    review_tmp.replace(review_path)
    for dest, records, key in pending_outputs:
        atomic_json(dest, records)
        report['splits'][key]['candidate_path'] = str(dest)
        report['splits'][key]['candidate_sha256'] = sha_file(dest)
    report['review_path'] = str(review_path)
    report['elapsed_seconds'] = time.monotonic()-start
    report_path = cache_dir/('pilot_summary.json' if args.pilot else 'summary.json')
    atomic_json(report_path,report)
    db.close()
    print('Summary:',report_path,flush=True)
    print('Review:',review_path,flush=True)
    print('Original annotations unchanged. Candidate directories are NOT activated.',flush=True)


if __name__ == '__main__':
    main()
