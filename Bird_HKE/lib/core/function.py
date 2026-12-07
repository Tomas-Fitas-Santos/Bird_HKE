import time
import logging
import os
import numpy as np
import torch
import torch.nn as nn
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.evaluate import accuracy
from core.inference import get_pose_output_preds, get_max_preds
from models.common.uncertainty import spatial_probability
from utilities.transforms import flip_back
from utilities.vis import save_debug_images
from utilities.reproducibility import accumulation_group_size
from utilities.utilities import clip_pose_and_auxiliary_gradients
from utilities.training_performance import (gpu_heatmap_accuracy, float_outputs, accumulation_sample_weight)


logger = logging.getLogger(__name__)

test_epoch = 0


def _last_output(outputs):
    return outputs[-1] if isinstance(outputs, list) else outputs


def _location_maps(output):
    # Training accuracy and debug images must use the exact pose heatmaps used
    # by the baseline, never the auxiliary probability representation.
    return output['location_logits'] if isinstance(output, dict) else output


def _compute_loss(criterion, outputs, target, target_weight, meta):
    if isinstance(outputs, list):
        return sum(
            criterion(item, target, target_weight, meta) for item in outputs
        )
    return criterion(outputs, target, target_weight, meta)


def _flip_back_output(output, flip_pairs, device, fast=False):
    if fast:
        def flip_map(tensor):
            result = tensor.flip(-1)
            for left, right in flip_pairs:
                result[:, [left, right]] = result[:, [right, left]]
            return result
        if not isinstance(output, dict):
            return flip_map(output)
        result = {key: flip_map(output[key])
                  for key in ('location_logits', 'probability_maps')}
        for key in ('quality_logits', 'visibility_logits'):
            values = output[key].clone()
            for left, right in flip_pairs:
                values[:, [left, right]] = values[:, [right, left]]
            result[key] = values
        return result
    if not isinstance(output, dict):
        flipped = flip_back(output.detach().cpu().numpy(), flip_pairs)
        return torch.from_numpy(flipped.copy()).to(device)

    result = {}
    for key in ('location_logits', 'probability_maps'):
        flipped = flip_back(output[key].detach().cpu().numpy(), flip_pairs)
        result[key] = torch.from_numpy(flipped.copy()).to(device)
    for key in ('quality_logits', 'visibility_logits'):
        values = output[key].clone()
        for left, right in flip_pairs:
            values[:, [left, right]] = values[:, [right, left]]
        result[key] = values
    return result


def _average_pose_outputs(config, first, second):
    if not isinstance(first, dict):
        return (first + second) * 0.5
    logits = (first['location_logits'] + second['location_logits']) * 0.5
    return {
        'location_logits': logits,
        'probability_maps': spatial_probability(
            logits,
            distribution=config.UNCERTAINTY.DISTRIBUTION,
            temperature=config.UNCERTAINTY.TEMPERATURE,
        ),
        'quality_logits': (first['quality_logits'] + second['quality_logits']) * 0.5,
        'visibility_logits': (
            first['visibility_logits'] + second['visibility_logits']
        ) * 0.5,
    }

def train(config, train_loader, model, criterion, optimizer, epoch,
          output_dir, tb_log_dir, writer_dict, grad_accum_steps=None, ema=None):
    if config.MODEL.STRUCTURED.ENABLED:
        from core.structured_training import train_structured
        return train_structured(config, train_loader, model, criterion, optimizer,
                                epoch, grad_accum_steps, ema)
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()

    # switch to train mode
    model.train()

    if grad_accum_steps is None:
        grad_accum_steps = getattr(config.TRAIN, 'GRAD_ACCUM_STEPS', 1)
    accum_steps = int(grad_accum_steps)
    if accum_steps < 1:
        accum_steps = 1
    perf = getattr(config, 'PERFORMANCE', None)
    fast_metrics = bool(getattr(perf, 'GPU_METRICS', False))
    use_amp = getattr(perf, 'AMP_DTYPE', 'fp32') == 'bf16'
    set_to_none = bool(getattr(perf, 'SET_TO_NONE', True))
    sample_weighted = bool(getattr(perf, 'SAMPLE_WEIGHTED_ACCUMULATION', False))
    optimizer.zero_grad(set_to_none=set_to_none)
    loss_sum = acc_sum = acc_count = None
    samples_seen = 0
    finite = None

    end = time.time()
    for i, (input, target, target_weight, meta) in enumerate(train_loader):

        # measure data loading time
        data_time.update(time.time() - end)

        # compute output
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        target_weight = target_weight.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(input)
        if use_amp:
            outputs = float_outputs(outputs)

        output = _last_output(outputs)
        # Keep losses, reductions and master parameters in FP32.
        loss = _compute_loss(criterion, outputs, target, target_weight, meta)
        location_output = _location_maps(output)

        num_images = input.size(0)
        if fast_metrics:
            value = loss.detach().float()
            loss_sum = value * num_images if loss_sum is None else loss_sum + value * num_images
            samples_seen += num_images
        else:
            losses.update(loss.item(), num_images)
        if use_amp:
            ok = torch.isfinite(loss.detach())
            finite = ok if finite is None else finite & ok

        # compute gradient and do update step
        # The last accumulation group can be shorter than accum_steps. Divide
        # by its real size so its gradients are not silently underweighted.
        group_size = accumulation_group_size(i, len(train_loader), accum_steps)
        weight = (accumulation_sample_weight(train_loader, i, accum_steps, num_images)
                  if sample_weighted else 1.0 / group_size)
        (loss * weight).backward()
        should_step = ((i + 1) % accum_steps == 0) or ((i + 1) == len(train_loader))
        if should_step:
            clip_norm = getattr(config.TRAIN, 'CLIP_GRAD_NORM', 0.0)
            if clip_norm and clip_norm > 0:
                norms = clip_pose_and_auxiliary_gradients(model, max_norm=clip_norm)
                if use_amp:
                    for norm in norms.values():
                        finite = finite & torch.isfinite(norm)
            if use_amp and not bool(finite):
                raise FloatingPointError('Non-finite BF16 loss or gradient; retry in FP32.')
            optimizer.step()
            if ema is not None:
                ema.update(model)
            optimizer.zero_grad(set_to_none=set_to_none)

        if fast_metrics:
            score, count = gpu_heatmap_accuracy(location_output, target)
            acc_sum = score if acc_sum is None else acc_sum + score
            acc_count = count if acc_count is None else acc_count + count
        else:
            output_np = location_output.detach().cpu().numpy()
            target_np = target.detach().cpu().numpy()
            _, avg_acc, cnt, pred = accuracy(output_np, target_np)
            acc.update(avg_acc, cnt)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % config.PRINT_FREQ == 0:
            if fast_metrics:
                # Synchronize only for actual log/debug output.
                loss_values = torch.stack((loss.detach().float(), loss_sum / samples_seen))
                losses.val, losses.avg = loss_values.cpu().tolist()
                scores = torch.stack((score / count.clamp_min(1), acc_sum / acc_count.clamp_min(1)))
                acc.val, acc.avg = scores.cpu().tolist()
                output_np = location_output.detach().float().cpu().numpy()
                target_np = target.detach().cpu().numpy()
                pred, _ = get_max_preds(output_np)
            # Peak distance diagnostics (pixel and normalized PCK distance)
            try:
                pred_xy, _ = get_max_preds(output_np)
                gt_xy, _ = get_max_preds(target_np)
                vis = target_weight.detach().cpu().numpy()[:, :, 0] > 0.5
                if np.any(vis):
                    peak_dist = np.linalg.norm(pred_xy - gt_xy, axis=2)[vis].mean()
                    h = output_np.shape[2]
                    w = output_np.shape[3]
                    norm = np.array([h, w], dtype=np.float32) / 10.0
                    peak_dist_norm = np.linalg.norm((pred_xy - gt_xy) / norm, axis=2)[vis].mean()
                else:
                    peak_dist = 0.0
                    peak_dist_norm = 0.0
            except Exception:
                peak_dist = 0.0
                peak_dist_norm = 0.0
            components = getattr(criterion, 'last_components', {})
            component_text = ''.join(
                f'\tUQ-{name} {value:.5f}' for name, value in components.items()
            )
            msg = ('Epoch: [{0}][{1}/{2}]\t' \
                  'Time {batch_time.val:.3f}s ({batch_time.avg:.3f}s)\t' \
                  'Speed {speed:.1f} samples/s\t' \
                  'Data {data_time.val:.3f}s ({data_time.avg:.3f}s)\t' \
                  'Loss {loss.val:.5f} ({loss.avg:.5f})\t' \
                  'Accuracy {acc.val:.3f} ({acc.avg:.3f})\t' \
                  'PeakDist {peak_dist:.3f}\t' \
                  'PeakDistN {peak_dist_norm:.3f}'.format(
                      epoch, i, len(train_loader), batch_time=batch_time,
                      speed=input.size(0)/batch_time.val,
                      data_time=data_time, loss=losses, acc=acc,
                      peak_dist=peak_dist, peak_dist_norm=peak_dist_norm)
                  + component_text)

            logger.info(msg)
            # Do not write per-batch text logs per user preference.

            if writer_dict:
                writer = writer_dict['writer']
                global_steps = writer_dict['train_global_steps']
                writer.add_scalar('train_loss', losses.val, global_steps)
                writer.add_scalar('train_acc', acc.val, global_steps)
                writer_dict['train_global_steps'] = global_steps + 1

            prefix = '{}_{}'.format(os.path.join(output_dir, 'train'), i)

            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            save_debug_images(config, input, meta, target, pred*4, location_output,
                              prefix)
    # Include every batch, including those between logging intervals.
    if fast_metrics and acc_sum is not None:
        return float((acc_sum / acc_count.clamp_min(1)).item())
    return acc.avg



val_losses = []
val_accuracies = []

def validate(config, val_loader, val_dataset, model, criterion, output_dir,
             tb_log_dir, writer_dict, epoch):
    if config.MODEL.STRUCTURED.ENABLED:
        from core.structured_training import validate_structured
        return validate_structured(config, val_loader, val_dataset, model, criterion,
                                   output_dir, epoch)
    
    batch_time = AverageMeter()
    losses = AverageMeter()
    acc = AverageMeter()

    # switch to evaluate mode
    model.eval()

    num_samples = len(val_dataset)
    all_preds = np.zeros(
        (num_samples, config.MODEL.NUM_JOINTS, 3),
        dtype=np.float32
    )
    all_boxes = np.zeros((num_samples, 6))
    image_path = []
    filenames = []
    imgnums = []
    idx = 0
    fast_validation = bool(getattr(getattr(config, 'PERFORMANCE', None), 'FAST_VALIDATION', False))
    with (torch.inference_mode() if fast_validation else torch.no_grad()):
        end = time.time()
        for i, (input, target, target_weight, meta) in enumerate(val_loader):

            #input = input.permute(0, 3, 1, 2)
            # compute output
            input = input.cuda(non_blocking=True)
            outputs = model(input)
            output = _last_output(outputs)

            if config.TEST.FLIP_TEST:
                input_flipped = input.flip(3)
                outputs_flipped = model(input_flipped)

                output_flipped = _flip_back_output(
                    _last_output(outputs_flipped), val_dataset.flip_pairs, input.device,
                    fast=fast_validation
                )


                # feature is not aligned, shift flipped heatmap for higher accuracy
                if config.TEST.SHIFT_HEATMAP:
                    if isinstance(output_flipped, dict):
                        output_flipped['location_logits'][:, :, :, 1:] = \
                            output_flipped['location_logits'].clone()[:, :, :, 0:-1]
                    else:
                        output_flipped[:, :, :, 1:] = \
                            output_flipped.clone()[:, :, :, 0:-1]

                output = _average_pose_outputs(config, output, output_flipped)

            target = target.cuda(non_blocking=True)
            target_weight = target_weight.cuda(non_blocking=True)

            loss = criterion(output, target, target_weight, meta)
            location_output = _location_maps(output)

            num_images = input.size(0)
            # measure accuracy and record loss
            losses.update(loss.item(), num_images)
            output_np = location_output.cpu().numpy()
            target_np = target.cpu().numpy()
            _, avg_acc, cnt, pred = accuracy(output_np, target_np)

            acc.update(avg_acc, cnt)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            c = meta['center'].numpy()
            #print("Center:",c)
            s = meta['scale'].numpy()
            #print("Scale:",s)
            score = meta['score'].numpy()

            preds, maxvals = get_pose_output_preds(config, output, c, s)

            bbox_offset = meta.get('bbox_offset', None)
            if bbox_offset is not None:
                try:
                    offset_np = bbox_offset.numpy()
                    preds[:, :, 0] += offset_np[:, 0:1]
                    preds[:, :, 1] += offset_np[:, 1:2]
                except Exception:
                    pass

            all_preds[idx:idx + num_images, :, 0:2] = preds[:, :, 0:2]
            all_preds[idx:idx + num_images, :, 2:3] = maxvals
            # double check this all_boxes parts
            all_boxes[idx:idx + num_images, 0:2] = c[:, 0:2]
            all_boxes[idx:idx + num_images, 2:4] = s[:, 0:2]
            all_boxes[idx:idx + num_images, 4] = np.prod(s*200, 1)
            all_boxes[idx:idx + num_images, 5] = score
            image_path.extend(meta['image'])

            idx += num_images

            if i % config.PRINT_FREQ == 0:
                try:
                    pred_xy, _ = get_max_preds(output_np)
                    gt_xy, _ = get_max_preds(target_np)
                    vis = target_weight.detach().cpu().numpy()[:, :, 0] > 0.5
                    if np.any(vis):
                        peak_dist = np.linalg.norm(pred_xy - gt_xy, axis=2)[vis].mean()
                        h = output_np.shape[2]
                        w = output_np.shape[3]
                        norm = np.array([h, w], dtype=np.float32) / 10.0
                        peak_dist_norm = np.linalg.norm((pred_xy - gt_xy) / norm, axis=2)[vis].mean()
                    else:
                        peak_dist = 0.0
                        peak_dist_norm = 0.0
                except Exception:
                    peak_dist = 0.0
                    peak_dist_norm = 0.0
                msg = 'Validation: [{0}/{1}]\t' \
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t' \
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t' \
                      'Accuracy {acc.val:.3f} ({acc.avg:.3f})\t' \
                      'PeakDist {peak_dist:.3f}\t' \
                      'PeakDistN {peak_dist_norm:.3f}'.format(
                          i, len(val_loader), batch_time=batch_time,
                          loss=losses, acc=acc, peak_dist=peak_dist,
                          peak_dist_norm=peak_dist_norm)
                logger.info(msg)
                prefix = '{}_{}'.format(
                    os.path.join(output_dir, 'val'), i
                )
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                save_debug_images(config, input, meta, target, pred*4, location_output,
                                  prefix)

        name_values, perf_indicator = val_dataset.evaluate(
            config, all_preds, output_dir, all_boxes, image_path,
            filenames, imgnums
        )


        model_name = config.MODEL.NAME
        if isinstance(name_values, list):
            for name_value in name_values:
                _print_name_value(name_value, model_name)
        else:
            _print_name_value(name_values, model_name)

        if writer_dict:
            writer = writer_dict['writer']
            global_steps = writer_dict['valid_global_steps']
            writer.add_scalar(
                'valid_loss',
                losses.avg,
                global_steps
            )
            writer.add_scalar(
                'valid_acc',
                acc.avg,
                global_steps
            )
            if isinstance(name_values, list):
                for name_value in name_values:
                    writer.add_scalars(
                        'valid',
                        dict(name_value),
                        global_steps
                    )
            else:
                writer.add_scalars(
                    'valid',
                    dict(name_values),
                    global_steps
                )
            writer_dict['valid_global_steps'] = global_steps + 1

    # Return both the per-keypoint name_values and the overall perf indicator
    return name_values, perf_indicator


# markdown format output
def _print_name_value(name_value, full_arch_name):
    names = name_value.keys()
    values = name_value.values()
    num_values = len(name_value)
    logger.info(
        '| Arch ' +
        ' '.join(['| {}'.format(name) for name in names]) +
        ' |'
    )
    logger.info('|---' * (num_values+1) + '|')

    if len(full_arch_name) > 15:
        full_arch_name = full_arch_name[:8] + '...'
    logger.info(
        '| ' + full_arch_name + ' ' +
        ' '.join(['| {:.3f}'.format(value) for value in values]) +
         ' |'
    )


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0
