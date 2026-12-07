"""Read-only coordinate-frame diagnosis for BirdGaze crop supervision.

Samples the same annotation records as audit_structured_annotations.py.
Exports actual loader crops, source-image overlays and quantitative geometry
checks. Alternative interpretations are hypotheses, never label corrections.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config.default import _C, update_config
from dataset.birdgaze import BirdGazeDataset
from lib.utilities.transforms import get_affine_transform

COLORS = [(0, 220, 255), (40, 220, 40), (255, 120, 40), (220, 40, 220)]


def inside(xy, bounds):
    return np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy < np.asarray(bounds)).all(1)


def apply_affine(xy, center, scale, size):
    mat = get_affine_transform(np.asarray(center), np.asarray(scale), 0, np.asarray(size))
    return xy @ mat[:, :2].T + mat[:, 2]


def count_inside(xy, mask, bounds):
    return int((inside(xy, bounds) & mask).sum())


def draw_panel(image, xy, valid, title, bbox=None, center=None):
    """Resize for viewing; do not silently clamp out-of-image points."""
    h, w = image.shape[:2]
    factor = min(420 / w, 320 / h)
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((360, 440, 3), 245, dtype=np.uint8)
    xoff, yoff = (440 - nw) // 2, 30 + (320 - nh) // 2
    canvas[yoff:yoff + nh, xoff:xoff + nw] = small
    def point(p):
        return (round(float(p[0]) * nw / w + xoff),
                round(float(p[1]) * nh / h + yoff))
    if bbox is not None and np.isfinite(bbox).all():
        p1, p2 = point(bbox[:2]), point(bbox[2:])
        cv2.rectangle(canvas, p1, p2, (0, 120, 255), 2)
    if center is not None and np.isfinite(center).all() and inside(np.asarray(center)[None], (w,h))[0]:
        cv2.drawMarker(canvas, point(center), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
    for i, p in enumerate(xy):
        if valid[i] and inside(p[None], (w, h))[0]:
            pt = point(p)
            cv2.circle(canvas, pt, 5, COLORS[i], -1)
            cv2.putText(canvas, str(i), (pt[0]+7, pt[1]+2), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (0,0,0), 2, cv2.LINE_AA)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (20,20,20), 1, cv2.LINE_AA)
    return canvas


def examine(dataset, index, image):
    rec = dataset.db[index]
    xy = np.asarray(rec['joints_3d'][:, :2], dtype=float)
    valid = np.asarray(rec['joints_3d_valid'][:,0] > 0)
    center = np.asarray(rec['center'], dtype=float)
    scale = np.asarray(rec['scale'], dtype=float)
    h, w = image.shape[:2]
    rgb, _, weights, meta = dataset[index]
    crop = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if dataset.color_rgb else rgb
    post_xy = np.asarray(meta['joints'][:, :2], dtype=float)
    off = np.asarray(meta['bbox_offset'], dtype=float)
    size = tuple(int(v) for v in dataset.image_size)
    bbox = rec.get('bbox')
    bbox = np.asarray(bbox, dtype=float).reshape(-1) if bbox is not None else None
    if bbox is not None and bbox.size != 4:
        bbox = None
    crop_rect = np.array([0,0,w,h], dtype=float)
    if bbox is not None and np.isfinite(bbox).all():
        a = np.maximum(0, np.floor(bbox[:2]))
        b = np.minimum([w,h], np.ceil(bbox[2:]))
        if (b > a).all():
            crop_rect = np.concatenate((a,b))
    crop_wh = crop_rect[2:] - crop_rect[:2]
    mid = (crop_rect[:2] + crop_rect[2:]) / 2
    # Coordinate hypotheses in full-image frame. All counts concern target
    # bounds, not anatomical accuracy; visual inspection is still required.
    hypotheses = {}
    for pn, p in [('points_full', xy), ('points_crop_relative', xy+off)]:
        for cn, c in [('center_full', center), ('center_crop_relative', center+off),
                      ('center_bbox_midpoint', mid)]:
            if not np.isfinite(c).all() or not np.isfinite(scale).all() or scale[0] <= 0:
                continue
            transformed = apply_affine(p-off, c-off, scale, size)
            hypotheses[pn+'/'+cn] = count_inside(transformed, valid, size)
    # Positive scale derived only from detector box, not GT (diagnostic).
    box_scale = np.repeat(max(crop_wh) * 1.25 / 200., 2)
    for pn,p in [('points_full',xy), ('points_crop_relative',xy+off)]:
        transformed = apply_affine(p-off, mid-off, box_scale, size)
        hypotheses[pn+'/bbox_center_and_scale'] = count_inside(transformed, valid, size)
    # Also report EXIF because orientation metadata can create an image/label
    # mismatch; production loader deliberately ignores EXIF orientation.
    try:
        with Image.open(rec['image']) as im:
            orientation = int(im.getexif().get(274,1))
            pil_size = list(im.size)
    except (OSError, ValueError, TypeError):
        orientation, pil_size = None, None
    actual = int((weights[:,0] > 0).sum())
    raw_count = int(valid.sum())
    record = {
        'image': rec['image'], 'source': rec.get('source'), 'raw_count': raw_count,
        'actual_count': actual, 'image_wh': [w,h], 'pil_wh': pil_size,
        'exif_orientation': orientation, 'bbox_xyxy_as_loaded': None if bbox is None else bbox.tolist(),
        'actual_crop_rect': crop_rect.tolist(), 'bbox_offset': off.tolist(),
        'stored_center': center.tolist(), 'loader_scale_after_padding': scale.tolist(),
        'actual_affine_center': np.asarray(meta['center']).tolist(),
        'actual_affine_scale': np.asarray(meta['scale']).tolist(),
        'raw_points': xy.tolist(), 'raw_valid_mask': valid.tolist(),
        'actual_transformed_points': post_xy.tolist(), 'actual_valid_mask': (weights[:,0]>0).tolist(),
        'raw_points_in_full_image': count_inside(xy, valid, (w,h)),
        'raw_points_in_bbox': count_inside(xy-crop_rect[:2], valid, crop_wh),
        'raw_points_in_crop_relative_frame': count_inside(xy, valid, crop_wh),
        'hypothetical_valid_target_counts': hypotheses
    }
    source_full = draw_panel(image, xy, valid, 'Source: stored points', bbox, center)
    source_relative = draw_panel(image, xy+off, valid, 'Hypothesis: crop-relative points', bbox, center+off)
    actual_panel = draw_panel(crop, post_xy, valid, 'Actual loader crop: %d/%d valid' % (actual, raw_count))
    # Show proposed box-only geometry with original source-frame annotations.
    x1,y1,x2,y2 = crop_rect.astype(int)
    boxed = image[y1:y2,x1:x2]
    mat = get_affine_transform(mid-crop_rect[:2], box_scale, 0, np.asarray(size))
    alternative = cv2.warpAffine(boxed, mat, size, flags=cv2.INTER_LINEAR)
    alt_points = apply_affine(xy-crop_rect[:2], mid-crop_rect[:2], box_scale, size)
    alternate_panel = draw_panel(alternative, alt_points, valid, 'Hypothesis: bbox centre/scale')
    return record, np.vstack((np.hstack((source_full,source_relative)),
                              np.hstack((actual_panel,alternate_panel))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--source', default='NABirds')
    parser.add_argument('--split', choices=['train','val'], default='train')
    parser.add_argument('--root', default=None)
    parser.add_argument('--output', default='/tmp/birdgaze_crop_diagnosis')
    parser.add_argument('--max-failed-panels', type=int, default=16)
    parser.add_argument('--max-control-panels', type=int, default=4)
    args = parser.parse_args()
    cfg = _C.clone()
    update_config(cfg, SimpleNamespace(cfg=args.cfg, opts=['DATASET.ROOT', args.root] if args.root else [],
                                      modelDir='', logDir=''))
    if cfg.MODEL.TARGET_TYPE != 'simcc' or cfg.DATASET.DATA_FORMAT == 'zip':
        raise ValueError('Use structured configuration with individual image files')
    dataset = BirdGazeDataset(cfg, cfg.DATASET.ROOT, args.split, False,
                              sample_count=args.samples, sample_seed=args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    records, errors, panels = [], [], []
    counters = Counter()
    recovery = Counter()
    for i, rec in enumerate(dataset.db):
        if rec.get('source') != args.source:
            continue
        try:
            image = cv2.imread(rec['image'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError('Could not read source image')
            row, panel = examine(dataset, i, image)
        except (ValueError, OSError, cv2.error) as exc:
            errors.append({'image': rec['image'], 'error': str(exc)})
            continue
        records.append(row)
        counters['examined'] += 1
        counters['raw_landmarks'] += row['raw_count']
        counters['actual_landmarks'] += row['actual_count']
        if row['raw_count'] > 0 and row['actual_count'] == 0:
            group = 'failed'
        elif row['actual_count'] < row['raw_count']:
            group = 'partial'
        else:
            group = 'control'
        counters[group] += 1
        if group != 'control':
            for name, n in row['hypothetical_valid_target_counts'].items():
                if n == row['raw_count']:
                    recovery[name] += 1
        if group != 'control':
            limit = args.max_failed_panels
            key = 'failed_panels'
        else:
            limit = args.max_control_panels
            key = 'control_panels'
        if counters[key] < limit:
            filename = out / ('%s_%03d_%s.jpg' % (group, i, Path(rec['image']).stem))
            if not cv2.imwrite(str(filename), panel):
                raise OSError('Failed writing '+str(filename))
            panels.append(filename)
            counters[key] += 1
    summary = {'config': args.cfg, 'split': args.split, 'source': args.source,
               'sample_seed': args.seed, 'total_sampled': len(dataset),
               'counts': dict(counters), 'hypotheses_full_recovery_on_affected': dict(recovery),
               'errors': errors}
    report = out / 'crop_diagnosis.json'
    report.write_text(json.dumps({'summary': summary, 'records': records}, indent=2), encoding='utf-8')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(report, report.name)
        for panel in panels:
            z.write(panel, panel.name)
    print(json.dumps(summary, indent=2))
    print('Diagnostic archive:', archive)
    print('No annotations or model files changed. Hypothesis counts do not establish anatomical correctness.')


if __name__ == '__main__':
    main()
