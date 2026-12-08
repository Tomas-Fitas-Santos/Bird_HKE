"""
Evaluation Metrics Module
Calculate PCK and other evaluation metrics against ground truth.
"""

import numpy as np
import math
import matplotlib.pyplot as plt
from pathlib import Path

# Pixel-scale stabilization of the ground-truth-independent jitter metric.
NORMALIZED_JITTER_EPSILON_PX = 1.0


def evaluate_poses(poses_initial, poses_final, gt_annotations, results_dir, fps=None, has_final=True, pred_bboxes=None):
    """
    Evaluate pose estimations against ground truth.
    
    Args:
        poses_initial: Initial pose estimates
        poses_final: Final smoothed pose estimates
        gt_annotations: Ground truth annotations
        results_dir: Directory to save results
    
    Returns:
        Dictionary of metrics
    """
    if gt_annotations is None:
        print("No ground truth provided - skipping evaluation")
        return {}
    
    print("\n=== Evaluating Poses ===")

    initial_dir = Path(results_dir) / 'initial'
    initial_dir.mkdir(parents=True, exist_ok=True)

    final_dir = Path(results_dir) / 'final'
    if has_final and poses_final is not None:
        final_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        'initial': _evaluate_split(
            poses_initial, gt_annotations, initial_dir, fps,
            label='Initial', pred_bboxes=pred_bboxes
        )
    }

    if has_final and poses_final is not None:
        metrics['final'] = _evaluate_split(
            poses_final, gt_annotations, final_dir, fps,
            label='Final', pred_bboxes=pred_bboxes
        )

    return metrics


def evaluate_jitter_only(poses_initial, poses_final, results_dir, fps=None, has_final=True):
    """Compute GT-independent temporal metrics (normalized jitter) and save them."""
    print("\n=== Evaluating Jitter (no GT) ===")

    dt = 1.0 / float(fps) if fps else 1.0
    pred_initial = np.asarray(poses_initial, dtype=float) if poses_initial is not None else None

    metrics = {}

    initial_dir = Path(results_dir) / 'initial'
    initial_dir.mkdir(parents=True, exist_ok=True)
    initial_temporal = _temporal_metrics(pred_initial, None, dt)
    metrics['initial'] = {k: initial_temporal[k] for k in ('normalized_jitter', 'normalized_jitter_epsilon_px', 'prediction_coverage', 'jitter_samples')}
    save_metrics(metrics['initial'], initial_dir, 'Initial')

    if has_final and poses_final is not None:
        final_dir = Path(results_dir) / 'final'
        final_dir.mkdir(parents=True, exist_ok=True)
        pred_final = np.asarray(poses_final, dtype=float)
        final_temporal = _temporal_metrics(pred_final, None, dt)
        metrics['final'] = {k: final_temporal[k] for k in ('normalized_jitter', 'normalized_jitter_epsilon_px', 'prediction_coverage', 'jitter_samples')}
        save_metrics(metrics['final'], final_dir, 'Final')

    return metrics


def _rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    del unique
    for group, count in enumerate(counts):
        if count > 1:
            members = inverse == group
            ranks[members] = ranks[members].mean()
    return ranks


def _spearman(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 2:
        return 0.0
    first_rank = _rankdata(first[valid])
    second_rank = _rankdata(second[valid])
    if np.std(first_rank) == 0 or np.std(second_rank) == 0:
        return 0.0
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def _calibration_metrics(confidence, target, bins=10):
    confidence = np.asarray(confidence, dtype=float)
    target = np.asarray(target, dtype=float)
    valid = np.isfinite(confidence) & np.isfinite(target)
    confidence = confidence[valid]
    target = target[valid]
    if confidence.size == 0:
        return 0.0, 0.0
    boundaries = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for index, (lower, upper) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        member = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if member.any():
            ece += member.mean() * abs(confidence[member].mean() - target[member].mean())
    return float(ece), float(np.mean((confidence - target) ** 2))


def evaluate_uncertainty_predictions(
    poses,
    uncertainties,
    gt_annotations,
    results_dir,
    pred_bboxes=None,
    similarity_sigma_fraction=0.05,
):
    """Evaluate UQ against annotated video frames without refitting calibration."""
    quality_values = []
    similarity_values = []
    visibility_probability = []
    visibility_target = []
    normalized_errors = []
    entropy_values = []
    major_std_values = []
    correct_values = []
    conformal_covered = []
    conformal_area_fraction = []

    for frame_index in range(min(len(poses), len(uncertainties), len(gt_annotations))):
        uncertainty = uncertainties[frame_index]
        if uncertainty is None:
            continue
        prediction = np.asarray(poses[frame_index], dtype=float)
        record = gt_annotations[frame_index]
        ground_truth = np.asarray(record.get('joints'), dtype=float)
        if prediction.shape != ground_truth.shape:
            continue

        explicit_valid = record.get('joints_valid')
        if explicit_valid is not None:
            coordinate_valid = np.asarray(explicit_valid).reshape(-1) > 0
        else:
            coordinate_valid = (
                np.isfinite(ground_truth).all(axis=1)
                & (ground_truth[:, 0] >= 0)
                & (ground_truth[:, 1] >= 0)
                & np.any(ground_truth != 0, axis=1)
            )
            if record.get('joints_vis') is not None:
                coordinate_valid |= _normalize_visibility(record['joints_vis']) > 0
        coordinate_valid &= np.isfinite(prediction).all(axis=1)

        bbox_size = _bbox_reference_size(record.get('bbox'))
        if bbox_size is None:
            bbox_size = _bbox_reference_size(
                _pred_bbox_for_frame(pred_bboxes, frame_index)
            )
        if bbox_size is None:
            bbox_size = float(record.get('scale', 1.0)) * 200.0 * math.sqrt(2)
        if bbox_size <= 0:
            continue

        error = np.linalg.norm(prediction - ground_truth, axis=1)
        normalized_error = error / bbox_size
        sigma = max(float(similarity_sigma_fraction) * bbox_size, 1e-6)
        similarity = np.exp(-(error ** 2) / (2 * sigma ** 2))

        quality = np.asarray(uncertainty['quality'], dtype=float).reshape(-1)
        entropy = np.asarray(uncertainty['normalized_entropy'], dtype=float).reshape(-1)
        major_std = np.asarray(uncertainty['major_minor_std'], dtype=float)[:, 0]
        quality_values.extend(quality[coordinate_valid])
        similarity_values.extend(similarity[coordinate_valid])
        normalized_errors.extend(normalized_error[coordinate_valid])
        entropy_values.extend(entropy[coordinate_valid])
        major_std_values.extend((major_std / bbox_size)[coordinate_valid])
        correct_values.extend((normalized_error[coordinate_valid] <= 0.05).astype(float))

        regions = uncertainty.get('conformal_region_rle_heatmap')
        affine = uncertainty.get('image_to_heatmap_affine')
        heatmap_size = uncertainty.get('heatmap_size')
        conformal_area = uncertainty.get('conformal_area_pixels')
        if regions is not None and affine is not None and heatmap_size is not None:
            affine = np.asarray(affine, dtype=float)
            heatmap_width, heatmap_height = np.asarray(heatmap_size, dtype=int)
            for joint in np.flatnonzero(coordinate_valid):
                heatmap_point = affine @ np.append(ground_truth[joint], 1.0)
                x = int(np.clip(round(heatmap_point[0]), 0, heatmap_width - 1))
                y = int(np.clip(round(heatmap_point[1]), 0, heatmap_height - 1))
                flat_index = y * heatmap_width + x
                covered = any(
                    int(start) <= flat_index < int(start) + int(length)
                    for start, length in regions[joint]
                )
                conformal_covered.append(float(covered))
                if conformal_area is not None:
                    area = np.asarray(conformal_area, dtype=float).reshape(-1)[joint]
                    conformal_area_fraction.append(area / (bbox_size ** 2))

        if record.get('joints_vis') is not None:
            known_visibility = _normalize_visibility(record['joints_vis']).reshape(-1)
            predicted_visibility = np.asarray(
                uncertainty['visibility_probability'], dtype=float
            ).reshape(-1)
            count = min(known_visibility.size, predicted_visibility.size)
            visibility_probability.extend(predicted_visibility[:count])
            visibility_target.extend((known_visibility[:count] > 0).astype(float))

    quality_ece, quality_brier = _calibration_metrics(
        quality_values, correct_values
    )
    visibility_ece, visibility_brier = _calibration_metrics(
        visibility_probability, visibility_target
    )
    quality_array = np.asarray(quality_values, dtype=float)
    correct_array = np.asarray(correct_values, dtype=float)
    if quality_array.size:
        order = np.argsort(-quality_array)
        cumulative_risk = np.cumsum(1.0 - correct_array[order]) / np.arange(
            1, quality_array.size + 1
        )
        coverage = np.arange(1, quality_array.size + 1) / quality_array.size
        integrate = getattr(np, 'trapezoid', None) or np.trapz
        selective_aurc = float(integrate(cumulative_risk, coverage))
    else:
        selective_aurc = 0.0

    metrics = {
        'quality_ECE': quality_ece,
        'quality_Brier': quality_brier,
        'visibility_ECE': visibility_ece,
        'visibility_Brier': visibility_brier,
        'quality_similarity_Spearman': _spearman(quality_values, similarity_values),
        'entropy_error_Spearman': _spearman(entropy_values, normalized_errors),
        'std_error_Spearman': _spearman(major_std_values, normalized_errors),
        'selective_PCK_risk_coverage_AUC': selective_aurc,
        'conformal_empirical_coverage': (
            float(np.mean(conformal_covered)) if conformal_covered else 0.0
        ),
        'conformal_mean_area_fraction': (
            float(np.mean(conformal_area_fraction))
            if conformal_area_fraction else 0.0
        ),
        'annotated_keypoints': float(len(quality_values)),
        'visibility_labels': float(len(visibility_target)),
        'conformal_keypoints': float(len(conformal_covered)),
    }
    uncertainty_path = Path(results_dir) / 'initial' / 'uncertainty_metrics.txt'
    uncertainty_path.parent.mkdir(parents=True, exist_ok=True)
    with uncertainty_path.open('w', encoding='utf-8') as handle:
        handle.write('=== Uncertainty Calibration Metrics (Initial) ===\n\n')
        for key, value in metrics.items():
            handle.write(f'{key}: {value:.6f}\n')
    print(f'Saved uncertainty metrics to: {uncertainty_path}')
    return metrics


def compute_pck(pred, gt_joints, visibility, ref_size, threshold=0.05, apply_visibility=True):
    """
    Compute PCK (Percentage of Correct Keypoints) for a single frame.
    
    Args:
        pred: Predicted joints (N, 2)
        gt_joints: Ground truth joints (N, 2)
        visibility: Visibility flags (N,)
        headsize: Reference size for normalization
        threshold: Distance threshold (default 0.05 = 5% of headsize)
    
    Returns:
        Array of binary correctness per joint
    """
    if pred is None or ref_size is None or ref_size <= 0:
        return np.zeros(len(gt_joints))

    pred = np.array(pred)
    if pred.shape != gt_joints.shape:
        return np.zeros(len(gt_joints))
    
    # Invalid or missing predictions fail only their own keypoint.
    pred_valid = np.isfinite(pred).all(axis=1) & (pred >= 0).all(axis=1)
    gt_valid = np.isfinite(gt_joints).all(axis=1) & (gt_joints >= 0).all(axis=1)
    distances = np.linalg.norm(pred - gt_joints, axis=1)
    correct = ((distances / float(ref_size) <= threshold)
               & pred_valid & gt_valid).astype(float)

    # Mask by visibility (optional)
    if apply_visibility:
        valid = visibility.astype(bool)
        correct[~valid] = 0.0
    
    return correct


def _normalize_visibility(vis):
    vis = np.array(vis)
    if vis.ndim == 2 and vis.shape[1] > 0:
        vis = vis[:, 0]
    return (vis > 0).astype(float)


def _bbox_reference_size(bbox):
    if bbox is None:
        return None
    try:
        if isinstance(bbox, (list, tuple)) and len(bbox) == 2 and len(bbox[0]) == 2:
            x1, y1 = bbox[0]
            x2, y2 = bbox[1]
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
        else:
            return None
        w = abs(float(x2) - float(x1))
        h = abs(float(y2) - float(y1))
        ref = max(w, h)
        return ref if ref > 0 else None
    except Exception:
        return None


def _pred_bbox_for_frame(pred_bboxes, frame_idx):
    if pred_bboxes is None or frame_idx >= len(pred_bboxes):
        return None

    frame_boxes = pred_bboxes[frame_idx]
    if not frame_boxes:
        return None

    # Common detector output shape: list of boxes per frame, use the first box.
    if isinstance(frame_boxes, (list, tuple)) and len(frame_boxes) > 0:
        first = frame_boxes[0]
        # If this is already [x1, y1, x2, y2], use it directly.
        if isinstance(first, (int, float, np.number)) and len(frame_boxes) == 4:
            return frame_boxes
        # If this is [[x1,y1,x2,y2], ...], return first box.
        if isinstance(first, (list, tuple)):
            return first

    return None


def _mean_masked(values, mask):
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if values.shape[0] == 0 or mask.sum() == 0:
        return 0.0
    return float(values[mask].mean())


def _auc_from_thresholds(pck_dict, thresholds):
    vals = []
    for thr in thresholds:
        if pck_dict[thr]:
            vals.append(np.mean(pck_dict[thr]))
        else:
            vals.append(0.0)
    if not vals:
        return 0.0
    if not any(pck_dict[thr] for thr in thresholds):
        return float('nan')
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    return float(integrate(vals, x=thresholds))


def _collect_gt_sequences(gt_annotations, max_len):
    gt_seq = []
    gt_vis_seq = []
    for frame_idx in range(min(len(gt_annotations), max_len)):
        gt_item = gt_annotations[frame_idx]
        gt_joints = np.asarray(gt_item.get('joints'), dtype=float).copy()
        if gt_joints.shape != (4, 2):
            raise ValueError(f'Invalid GT joint shape at frame {frame_idx}: {gt_joints.shape}')
        gt_vis = _normalize_visibility(gt_item.get('joints_vis', np.ones(4)))
        if gt_vis.shape != (4,):
            raise ValueError(f'Invalid GT visibility shape at frame {frame_idx}: {gt_vis.shape}')
        valid = np.isfinite(gt_joints).all(axis=1) & (gt_joints >= 0).all(axis=1)
        if gt_item.get('joints_valid') is not None:
            valid &= np.asarray(gt_item['joints_valid']).reshape(4) > 0
        else:
            valid &= np.any(gt_joints != 0, axis=1) | (gt_vis > 0)
        gt_joints[~valid] = np.nan
        gt_seq.append(gt_joints)
        gt_vis_seq.append(gt_vis)
    return np.array(gt_seq), np.array(gt_vis_seq)


def _temporal_metrics(pred_seq, gt_seq, dt, vis_seq=None, *, jitter_epsilon=NORMALIZED_JITTER_EPSILON_PX):
    """Jitter on valid predictions; GT derivative errors on visible valid joints."""
    if not np.isfinite(jitter_epsilon) or jitter_epsilon <= 0:
        raise ValueError('Jitter epsilon must be positive and finite')
    metrics = {
        'normalized_jitter_epsilon_px': float(jitter_epsilon),
        'normalized_jitter': float('nan'),
        'velocity_error': float('nan'),
        'acceleration_error': float('nan'),
        'prediction_coverage': float('nan'),
        'jitter_samples': 0,
        'velocity_samples': 0,
        'acceleration_samples': 0,
    }
    if pred_seq is None:
        return metrics
    pred_seq = np.asarray(pred_seq, dtype=float)
    if pred_seq.ndim != 3 or pred_seq.shape[0] == 0:
        return metrics
    pred_valid = np.isfinite(pred_seq).all(axis=2) & (pred_seq >= 0).all(axis=2)
    metrics['prediction_coverage'] = float(pred_valid.mean())
    if pred_seq.shape[0] >= 3:
        # Preserve the original normalized-jitter formula, but do not mask it
        # by GT visibility: this is a GT-independent descriptor.
        accel = pred_seq[2:] - 2 * pred_seq[1:-1] + pred_seq[:-2]
        span = pred_seq[2:] - pred_seq[:-2]
        nj = np.linalg.norm(accel, axis=2) / (np.linalg.norm(span, axis=2) / 2.0 + jitter_epsilon)
        mask = pred_valid[2:] & pred_valid[1:-1] & pred_valid[:-2]
        metrics['jitter_samples'] = int(mask.sum())
        metrics['normalized_jitter'] = _masked_mean(nj, mask)

    if gt_seq is None:
        return metrics
    gt_seq = np.asarray(gt_seq, dtype=float)
    if gt_seq.shape != pred_seq.shape:
        raise ValueError(f'GT/prediction sequence mismatch: {gt_seq.shape} vs {pred_seq.shape}')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f'Invalid frame interval: {dt}')
    gt_valid = np.isfinite(gt_seq).all(axis=2) & (gt_seq >= 0).all(axis=2)
    if vis_seq is not None:
        vis_seq = np.asarray(vis_seq)
        if vis_seq.shape != gt_valid.shape:
            raise ValueError(f'GT visibility shape mismatch: {vis_seq.shape}')
        gt_valid &= vis_seq > 0
    valid = pred_valid & gt_valid
    if len(pred_seq) >= 2:
        v_pred = np.diff(pred_seq, axis=0) / dt
        v_gt = np.diff(gt_seq, axis=0) / dt
        mask = valid[1:] & valid[:-1]
        metrics['velocity_samples'] = int(mask.sum())
        metrics['velocity_error'] = _masked_mean(np.linalg.norm(v_pred-v_gt, axis=2), mask)
        if len(pred_seq) >= 3:
            mask = valid[2:] & valid[1:-1] & valid[:-2]
            metrics['acceleration_samples'] = int(mask.sum())
            metrics['acceleration_error'] = _masked_mean(
                np.linalg.norm((np.diff(v_pred, axis=0)-np.diff(v_gt, axis=0))/dt, axis=2), mask)
    return metrics


def _masked_mean(values, mask):
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(values[mask].mean()) if mask.any() else float('nan')


def plot_pck_per_frame(pck_vals, results_dir, label):
    """Plot PCK over frames."""
    results_dir = Path(results_dir)
    
    plt.figure(figsize=(10, 6))
    
    frames = range(len(pck_vals))
    
    plt.plot(frames, pck_vals, label=label, color='green', linewidth=2)
    
    plt.xlabel('Frame', fontsize=21)
    plt.ylabel('PCK@0.05', fontsize=21)
    plt.title(f'Per-Frame PCK@0.05 ({label})', fontsize=23)
    plt.grid(True)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=16)
    plt.tight_layout()
    
    save_path = results_dir / 'PCK_per_frame.png'
    plt.savefig(save_path)
    plt.close()
    print(f'Saved: {save_path}')
def plot_pck_threshold_curve(pck_dict, thresholds, metrics, results_dir, label):
    results_dir = Path(results_dir)

    def _mean_curve(pck_map):
        return [np.mean(pck_map[thr]) if pck_map[thr] else float('nan') for thr in thresholds]

    x = thresholds
    y_vals = _mean_curve(pck_dict)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y_vals, label=f'{label} (AUC={metrics.get("PCK_AUC", 0.0):.4f})', color='green', linewidth=2)
    plt.fill_between(x, 0, y_vals, color='green', alpha=0.15)

    plt.xlabel('PCK Threshold', fontsize=21)
    plt.ylabel('PCK', fontsize=21)
    plt.title(f'PCK vs Threshold ({label})', fontsize=23)
    plt.grid(True)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=14)
    plt.tight_layout()

    save_path = results_dir / 'PCK_threshold_curve.png'
    plt.savefig(save_path)
    plt.close()
    print(f'Saved: {save_path}')


def _evaluate_split(poses, gt_annotations, results_dir, fps, label='Initial', pred_bboxes=None, *, write_outputs=True):
    thresholds = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20]
    poses = np.asarray(poses, dtype=float)
    if poses.shape != (len(gt_annotations), 4, 2):
        raise ValueError(f'Expected one four-keypoint prediction per GT frame: {poses.shape}, GT={len(gt_annotations)}')

    pck = {thr: [] for thr in thresholds}
    pck_vis = {thr: [] for thr in thresholds}
    pck_occ = {thr: [] for thr in thresholds}
    pck_frame = {thr: [] for thr in thresholds}
    ref_sizes = []
    gt_seq, gt_vis_seq = _collect_gt_sequences(gt_annotations, len(poses))
    normalized_errors = []

    for frame_idx, gt_item in enumerate(gt_annotations):
        gt_joints = gt_seq[frame_idx]
        gt_vis = gt_vis_seq[frame_idx]
        valid = np.isfinite(gt_joints).all(axis=1) & (gt_joints >= 0).all(axis=1)
        if not valid.any():
            for thr in thresholds:
                pck_frame[thr].append(float('nan'))
            continue

        # Use the same GT reference for all architectures. Never normalize by
        # a model's predicted bounding box. Keep the historical GT scale fallback.
        ref_size = _bbox_reference_size(gt_item.get('bbox'))
        if ref_size is None:
            ref_size = float(gt_item.get('scale', 0.0)) * 200.0 * math.sqrt(2)
        if not np.isfinite(ref_size) or ref_size <= 0:
            raise ValueError(f'Invalid GT normalization size at frame {frame_idx}')
        ref_sizes.append(ref_size)

        visible = valid & (gt_vis > 0)
        occluded = valid & ~visible
        pred = poses[frame_idx]
        pred_valid = np.isfinite(pred).all(axis=1) & (pred >= 0).all(axis=1)
        both = valid & pred_valid
        normalized_errors.extend((np.linalg.norm(pred[both] - gt_joints[both], axis=1) / ref_size).tolist())
        for thr in thresholds:
            values = compute_pck(pred, gt_joints, gt_vis, ref_size, threshold=thr, apply_visibility=False)
            # Missing GT is excluded; missing predictions are counted wrong.
            pck[thr].extend(values[valid].tolist())
            pck_vis[thr].extend(values[visible].tolist())
            pck_occ[thr].extend(values[occluded].tolist())
            pck_frame[thr].append(float(values[valid].mean()))

    def mean(values):
        return float(np.mean(values)) if values else float('nan')

    metrics = {}
    for thr in thresholds:
        metrics[f'PCK@{thr:.2f}_mean'] = mean(pck[thr])
        metrics[f'PCK@{thr:.2f}_visible_mean'] = mean(pck_vis[thr])
        metrics[f'PCK@{thr:.2f}_occluded_mean'] = mean(pck_occ[thr])
    metrics['PCK@0.05_threshold_px'] = mean(ref_sizes) * 0.05
    metrics['PCK_AUC'] = _auc_from_thresholds(pck, thresholds)
    metrics['PCK_AUC_visible'] = _auc_from_thresholds(pck_vis, thresholds)
    metrics['PCK_AUC_occluded'] = _auc_from_thresholds(pck_occ, thresholds)
    metrics['NME_valid_predictions'] = mean(normalized_errors)
    metrics['gt_valid_keypoints'] = len(pck[thresholds[0]])
    metrics['gt_visible_keypoints'] = len(pck_vis[thresholds[0]])
    metrics['gt_occluded_keypoints'] = len(pck_occ[thresholds[0]])
    metrics['gt_matched_predictions'] = len(normalized_errors)

    dt = 1.0 / float(fps) if fps else 1.0
    metrics.update(_temporal_metrics(poses, gt_seq, dt, gt_vis_seq))

    if write_outputs:
        if pck_frame[0.05]:
            plot_pck_per_frame(pck_frame[0.05], results_dir, label)
        plot_pck_threshold_curve(pck, thresholds, metrics, results_dir, label)
        save_metrics(metrics, results_dir, label)
    return metrics


def save_metrics(metrics, results_dir, label):
    """Save metrics to text file."""
    results_dir = Path(results_dir)

    save_path = results_dir / 'evaluation_metrics.txt'

    with open(save_path, 'w') as f:
        f.write(f"=== Evaluation Metrics ({label}) ===\n\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.10g}\n")

    print(f'Saved metrics to: {save_path}')


def calculate_endpoint_error(pred, gt):
    """
    Calculate average endpoint error.
    
    Args:
        pred: Predicted joints
        gt: Ground truth joints
    
    Returns:
        Mean euclidean distance
    """
    pred = np.array(pred)
    gt = np.array(gt)
    
    if np.any(np.isnan(pred)):
        return np.nan
    
    distances = np.linalg.norm(pred - gt, axis=1)
    return np.mean(distances)
