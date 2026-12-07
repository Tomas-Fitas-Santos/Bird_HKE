"""Paired raw-video evaluation of legacy and structured HR-Mamba-CG or Sum.

Uses the verified historical video/GT/detection batch, common RGB crops,
FP32 batched inference and each model's native validation decoder. No training,
no YOLO inference, no smoothing and no changes to historical results.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'Bird_HKE'))
from model_paths import run_directory
from lib.config.default import _C, update_config
from models import get_pose_net
from lib.core.inference import get_final_preds
from lib.core.structured_loss import average_simcc_flip, decode_simcc, coordinates_to_source
from lib.utilities.transforms import get_affine_transform
from tools.pose_estimator import POSE_TRANSFORM
from tools.utils import box_to_center_scale
from tools.detection_cache import load_frozen_cache
from tools.metrics import evaluate_poses, _collect_gt_sequences

METRICS = ('PCK@0.01_mean','PCK@0.03_mean','PCK@0.05_mean',
           'PCK@0.05_visible_mean','PCK@0.05_occluded_mean',
           'NME_valid_predictions','normalized_jitter','velocity_error',
           'acceleration_error','prediction_coverage','gt_valid_keypoints',
           'gt_matched_predictions','jitter_samples')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_model(config, weights, device, structured):
    cfg = _C.clone()
    update_config(cfg, SimpleNamespace(cfg=str(config), opts=[], modelDir='', logDir=''))
    if bool(cfg.MODEL.STRUCTURED.ENABLED) != structured or not cfg.DATASET.COLOR_RGB:
        raise ValueError(f'Unexpected model type or non-RGB training config: {config}')
    model = get_pose_net(cfg, is_train=False)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    if structured:
        model.strip_auxiliary_for_deployment()
    return cfg, model.to(device)


def crop(frame, boxes, size, expand):
    if not boxes:
        return None
    box = np.asarray(boxes[0], dtype=np.float64).reshape(2, 2)
    if not np.isfinite(box).all() or np.any(box[1] <= box[0]):
        raise ValueError(f'Invalid frozen bbox: {box}')
    center, scale = box_to_center_scale(box.tolist(), *size, bbox_expand=expand)
    h,w = frame.shape[:2]
    x1,y1 = np.clip(np.floor(box[0]).astype(int), [0,0], [w,h])
    x2,y2 = np.clip(np.ceil(box[1]).astype(int), [0,0], [w,h])
    if x2 <= x1 or y2 <= y1:
        return None
    offset = np.array([x1,y1], dtype=np.float32)
    center = center - offset
    rgb = cv2.cvtColor(frame[y1:y2,x1:x2], cv2.COLOR_BGR2RGB)
    patch = cv2.warpAffine(rgb, get_affine_transform(center, scale, 0, size),
                          tuple(size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return POSE_TRANSFORM(patch), center, scale, offset


def oracle_head_boxes(gt, size, target_span, expand):
    """Square GT-centred crops; all annotated valid landmarks, including occluded.

    The target is the maximum pairwise landmark distance in input pixels,
    not anatomical head width. Keep the 1.25 affine padding used by crop().
    Missing/degenerate head annotations fail rather than silently changing
    the evaluated frame set.
    """
    if size[0] != size[1] or not 0 < target_span <= size[0] / 2:
        raise ValueError('Oracle head span must be positive and <= half square input size')
    if not np.isfinite(expand) or expand <= 0:
        raise ValueError('Invalid bbox expansion')
    joints, _ = _collect_gt_sequences(gt, len(gt))
    boxes, spans = [], []
    for i, row in enumerate(joints):
        points = row[np.isfinite(row).all(axis=1)]
        if len(points) < 2:
            raise ValueError(f'Oracle crop requires at least two valid landmarks, frame {i}')
        span = float(np.linalg.norm(points[:,None] - points[None,:], axis=2).max())
        if span <= 0:
            raise ValueError(f'Degenerate head landmark span at frame {i}')
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        side = max(span * size[0] / (1.25 * expand * target_span),
                   1.10 * float(np.ptp(points, axis=0).max()), 2.0)
        box = np.concatenate([center-side/2, center+side/2]).tolist()
        boxes.append([box])
        spans.append(span * size[0] / (1.25 * expand * side))
    return boxes, spans


def heatmaps(output):
    if isinstance(output,list):
        output = output[-1]
    return output['location_logits'] if isinstance(output,dict) else output


@torch.inference_mode()
def predict(cfg, model, batch, centers, scales, offsets, structured):
    output = model(batch)
    flipped = model(batch.flip(-1))
    if structured:
        merged = average_simcc_flip(output, flipped, [0,2,1,3])
        xy, _ = decode_simcc(merged, cfg.MODEL.STRUCTURED.SIMCC_SPLIT)
        result = coordinates_to_source(xy, centers, scales, cfg.MODEL.IMAGE_SIZE, offsets)
    else:
        first = heatmaps(output)
        second = heatmaps(flipped)[:, [0,2,1,3]].flip(-1)
        if cfg.TEST.SHIFT_HEATMAP:
            second[...,1:] = second.clone()[...,:-1]
        xy,_ = get_final_preds(cfg, ((first+second)*.5).float().cpu().numpy(), centers, scales)
        result = xy + offsets[:,None,:]
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model coordinates')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-batch', required=True, type=Path)
    parser.add_argument('--scenario', choices=['OS','CS','FD'], default='OS')
    parser.add_argument('--variant', choices=['cg','sum'], default='cg', help='Matched legacy and structured architecture pair')
    parser.add_argument('--new-weights', type=Path)
    parser.add_argument('--old-weights', type=Path)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--video', nargs='+', help='Optional video stems; default all five')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--oracle-head-span', type=float, help='Diagnostic only: target GT head landmark span in model-input pixels; uses GT-centred crops instead of YOLO boxes')
    args = parser.parse_args()
    if args.batch_size < 1 or not torch.cuda.is_available():
        raise ValueError('Positive batch size and CUDA required')
    batch = args.historical_batch.resolve()
    legacy_id, legacy_suffix, structured_id = {
        'cg': ('hr-mamba-concat-gate', 'concat_gate', 'hr-mamba-cg-structured'),
        'sum': ('hr-mamba-sum', 'sum', 'hr-mamba-sum-structured'),
    }[args.variant]
    suffix = f'_oracle_head_{args.oracle_head_span:g}px' if args.oracle_head_span is not None else ''
    out = (args.output or REPO/'Bird_HKE/videos_experiments'/f'quick_{args.variant}_comparison'/
           (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+args.scenario+suffix)).resolve()
    old_config = batch/'configs'/f'hr_mamba_{args.scenario}_{legacy_suffix}.yaml'
    new_config = REPO/'Bird_HKE/experiments/Structured'/f'{args.variant}_{args.scenario}.yaml'
    record = next(r for r in read_json(batch/'checkpoint_manifest.json')
                  if r['model']==legacy_id and r['scenario']==args.scenario)
    old = (args.old_weights or run_directory(legacy_id,args.scenario)/'model_best.pth').resolve()
    new = (args.new_weights or run_directory(structured_id,args.scenario)/'model_best.pth').resolve()
    old_sha,new_sha = sha256(old),sha256(new)
    if old_sha != record['original_sha256']:
        raise ValueError('Old checkpoint differs from historical manifest')
    if old_sha == new_sha:
        raise ValueError('Both checkpoint files are identical')
    replay = {v['video']:v for v in read_json(batch/'historical_detection_replay.json')['videos']}
    manifest = {Path(v['source']).stem:v for v in read_json(batch/'video_manifest.json')}
    videos = read_json(batch/'run_config.json')['videos']
    if args.video:
        videos = [v for v in videos if Path(v['video']).stem in args.video]
        if {Path(v['video']).stem for v in videos} != set(args.video):
            raise ValueError('Unknown requested video')
    if not videos:
        raise ValueError('No videos selected')
    device = torch.device('cuda:0')
    models = [load_model(old_config,old,device,False), load_model(new_config,new,device,True)]
    size = list(models[0][0].MODEL.IMAGE_SIZE)
    if size != list(models[1][0].MODEL.IMAGE_SIZE):
        raise ValueError('Expected identical input resolution')
    if not all(c.TEST.FLIP_TEST for c,m in models):
        raise ValueError('Expected both validation configs to enable flip testing')
    out.mkdir(parents=True, exist_ok=False)
    provenance = {'variant':args.variant,'legacy_model_id':legacy_id,'structured_model_id':structured_id,'scenario':args.scenario,'old_checkpoint':str(old),'old_sha256':old_sha,
                  'updated_checkpoint':str(new),'updated_sha256':new_sha,
                  'old_config':str(old_config),'old_config_sha256':sha256(old_config),
                  'new_config':str(new_config),'new_config_sha256':sha256(new_config),
                  'batch_size':args.batch_size,'fp32':True,'flip_test':True,'filter':'none',
                  'common_rgb_hard_crop':True,'crop_source':'ground_truth_oracle' if args.oracle_head_span is not None else 'frozen_yolo',
                  'oracle_head_span_px':args.oracle_head_span,'videos':[]}
    rows=[]
    for v in videos:
        path=Path(v['video'])
        name=path.stem
        gt_path=batch/'ground_truth'/f'{name}.json'
        meta=manifest[name]
        if sha256(gt_path)!=meta['ground_truth_sha256'] or sha256(path)!=meta['sha256']:
            raise ValueError(f'Historical video or GT hash mismatch: {name}')
        gt=read_json(gt_path)
        cache=batch/'shared_detections'/name/'detections.json'
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        boxes=load_frozen_cache(cache,path,replay[name]['sha256'],len(gt),fps)
        provenance['videos'].append({'video':name,'video_sha256':meta['sha256'],
            'gt_sha256':meta['ground_truth_sha256'],'detection_sha256':replay[name]['sha256'],
            'bbox_expand':float(v.get('bbox_expand',1.0))})
        if args.oracle_head_span is not None:
            boxes, spans = oracle_head_boxes(gt, size, args.oracle_head_span,
                                            float(v.get('bbox_expand',1.0)))
            audit = {'mode':'ground_truth_oracle_not_end_to_end',
                     'requested_span_px':args.oracle_head_span,
                     'median_input_span_px':float(np.median(spans)),
                     'boxes':boxes,'input_spans_px':spans}
            (out/f'{name}_oracle_boxes.json').write_text(json.dumps(audit,indent=2))
            provenance['videos'][-1]['oracle_boxes_file'] = f'{name}_oracle_boxes.json'
            print(f'{name}: oracle head crops, median input span {np.median(spans):.2f}px',flush=True)
        predictions=np.full((2,len(gt),4,2),np.nan,dtype=np.float32)
        pending=[]
        def flush():
            if not pending:
                return
            indices, patches, centers, scales, offsets=zip(*pending)
            x=torch.stack(patches).to(device)
            for i,(cfg,model) in enumerate(models):
                predictions[i,list(indices)]=predict(cfg,model,x,np.asarray(centers),
                                                    np.asarray(scales),np.asarray(offsets),bool(i))
            pending.clear()
        count=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                if count>=len(gt):
                    raise ValueError(f'Extra decoded frames: {name}')
                item=crop(frame,boxes[count],size,float(v.get('bbox_expand',1.0)))
                if item is None and args.oracle_head_span is not None:
                    raise ValueError(f'Oracle crop outside source image: {name} frame {count}')
                if item is not None:
                    pending.append((count,*item))
                if len(pending)>=args.batch_size:
                    flush()
                count+=1
            flush()
        finally:
            cap.release()
        if count!=len(gt):
            raise ValueError(f'Video frame count differs: {name} {count} vs {len(gt)}')
        for label,pred in zip(('original','updated'),predictions):
            folder=out/label/name
            folder.mkdir(parents=True)
            np.save(folder/'raw_predictions.npy',pred)
            metrics=evaluate_poses(pred,None,gt,folder,fps=fps,has_final=False,pred_bboxes=boxes)['initial']
            row={'model':label,'video':name,**{k:metrics[k] for k in METRICS}}
            rows.append(row)
            print(name,label, {k:row[k] for k in METRICS[:7]},flush=True)
        with (out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['model','video',*METRICS])
            writer.writeheader()
            writer.writerows(rows)
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print('Per-video results:',out/'comparison.csv',flush=True)
    for label in ('original','updated'):
        selected=[r for r in rows if r['model']==label]
        print(label,'unweighted video means:',
              {k:float(np.mean([r[k] for r in selected if np.isfinite(r[k])]))
               if any(np.isfinite(r[k]) for r in selected) else float('nan') for k in METRICS[:10]},flush=True)


if __name__=='__main__':
    main()
