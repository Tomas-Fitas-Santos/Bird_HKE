"""Read-only ViTPose-B and PoseBH-B video adapters.

Training remains in the isolated comparison trainers. Video inference uses
the trained architecture, its shared BirdGaze source-crop/BGR normalization,
and its original validation decoder. No upstream training imports are needed.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from comparison_models.common.birdgaze.dataset import (
    IMAGE_SIZE, MEAN, STD, affine_matrix, decode_image_coordinates,
)
from comparison_models.common.birdgaze.geometry import clip_original_bbox

EXTERNAL_VIDEO_MODELS = ("vitpose-b", "posebh-b", "rtmpose-m")


def build_external_model(name):
    if name == "vitpose-b":
        from comparison_models.vitpose.model import ViTPoseB
        return ViTPoseB()
    if name == "posebh-b":
        from comparison_models.posebh.model import PoseBHBirdGazeB
        return PoseBHBirdGazeB()
    if name == "rtmpose-m":
        from tools.rtmpose_video import build_rtmpose
        return build_rtmpose()
    raise ValueError(f"Unsupported external video model: {name}")


def validation_heatmaps(name, output):
    if name == "posebh-b":
        # Match PoseBHTrainer.validation_heatmaps, which uses the main
        # regression heatmaps, not the auxiliary prototype similarity maps.
        output = output[0]
    elif name != "vitpose-b":
        raise ValueError(f"Unsupported external video model: {name}")
    if not isinstance(output, torch.Tensor) or output.ndim != 4 or tuple(output.shape[1:]) != (4, 64, 64):
        raise ValueError("Expected validation heatmaps [B,4,64,64]")
    return output


def prepare_crop(image, box, bbox_expand=1.0):
    """Use a detector box as the source crop, never ground-truth keypoints."""
    xy = np.asarray(box, dtype=np.float32).reshape(4)
    if not np.isfinite(xy).all() or xy[2] <= xy[0] or xy[3] <= xy[1]:
        raise ValueError(f"Invalid detection box: {box}")
    if not np.isfinite(bbox_expand) or bbox_expand <= 0:
        raise ValueError("bbox_expand must be positive")
    crop = clip_original_bbox(xy, image.shape[1], image.shape[0])
    if crop is None:
        raise ValueError("Detection lies outside image")
    x0, y0, x1, y1 = crop
    offset = np.asarray([x0, y0], dtype=np.float32)
    center = (xy[:2] + xy[2:]) / 2 - offset
    scale = np.float32(max(xy[2]-xy[0], xy[3]-xy[1]) / 200 * 1.25 * bbox_expand)
    patch = cv2.warpAffine(
        image[y0:y1, x0:x1], affine_matrix(center, scale, 0, IMAGE_SIZE),
        (IMAGE_SIZE, IMAGE_SIZE), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    chw = patch.transpose(2, 0, 1).astype(np.float32) / 255.
    chw = (chw - MEAN) / STD
    return torch.from_numpy(chw.copy()).unsqueeze(0), center, scale, offset


def predict_external_pose(name, model, image, box, device, bbox_expand=1.0):
    if name == "rtmpose-m":
        from tools.rtmpose_video import predict_rtmpose
        return predict_rtmpose(model, image, box, device, bbox_expand)
    tensor, center, scale, offset = prepare_crop(image, box, bbox_expand)
    with torch.inference_mode():
        heatmaps = validation_heatmaps(name, model(tensor.to(device))).float().cpu().numpy()
    if not np.isfinite(heatmaps).all():
        raise ValueError("Non-finite external heatmaps")
    coords = decode_image_coordinates(heatmaps, center[None], np.asarray([scale]), offset[None])
    # Same raw-peak score convention as native deterministic heatmap inference.
    scores = heatmaps.reshape(heatmaps.shape[0], 4, -1).max(axis=-1, keepdims=True)
    return coords, scores
