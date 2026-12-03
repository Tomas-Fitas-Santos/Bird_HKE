"""Read-only adapter for the historical Titan RTMPose-M checkpoint.

Use pinned MMPose native affine, RGB normalization, flip-test and SimCC
decoder. No GT keypoints or model outputs from other architectures are used.
"""
from pathlib import Path
import sys
import subprocess

import numpy as np
import torch

from comparison_models.common.birdgaze.geometry import clip_original_bbox

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / ".external_pose_sources/rtmpose"
PIN = "759b39c13fea6ba094afc1fa932f51dc1b11cbf9"


def build_rtmpose():
    revision = subprocess.check_output(
        ["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"Unexpected MMPose source revision {revision}")
    overlay = ROOT / ".external_pose_sources/rtmpose_birdgaze_overlay"
    sys.path.insert(0,str(overlay))
    import mmpose
    if Path(mmpose.__file__).resolve().parent != (overlay/"mmpose").resolve():
        raise RuntimeError("RTMPose requires the pinned MMPose overlay")
    from mmengine.config import Config
    from mmpose.utils import register_all_modules
    from mmpose.registry import MODELS
    from comparison_models.rtmpose.model import BirdGazeRTMPoseEstimator
    register_all_modules(init_default_scope=True)
    conf = Config.fromfile(UPSTREAM/"projects/rtmpose/rtmpose/animal_2d_keypoint/rtmpose-m_8xb64-210e_ap10k-256x256.py").model
    conf.type = "BirdGazeRTMPoseEstimator"
    conf.backbone._scope_ = "mmpose"
    conf.backbone.type = "CSPNeXt"
    conf.backbone.init_cfg = None
    conf.backbone.norm_cfg = dict(type="BN")
    conf.head.out_channels = 4
    conf.test_cfg.flip_test = True
    return MODELS.build(conf)


def load_rtmpose_state(path):
    # Trusted local checkpoints produced on Titan contain non-tensor RNG
    # metadata. MMEngine 0.10.7 EMAHook stores averaged deployment weights
    # under state_dict and original training weights under ema_state_dict.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint,dict) or not isinstance(checkpoint.get("state_dict"),dict):
        raise ValueError("Expected historical MMEngine checkpoint")
    if "ema_state_dict" not in checkpoint:
        raise ValueError("Expected EMA-trained RTMPose checkpoint; inspect provenance")
    state = checkpoint["state_dict"]
    if not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError("Invalid RTMPose state_dict")
    return state


def predict_rtmpose(model,image,box,device,bbox_expand=1.0):
    from mmpose.datasets.transforms import GetBBoxCenterScale, TopdownAffine
    from mmpose.structures import PoseDataSample
    xy = np.asarray(box,dtype=np.float32).reshape(4)
    if not np.isfinite(xy).all() or xy[2]<=xy[0] or xy[3]<=xy[1] or not np.isfinite(bbox_expand) or bbox_expand<=0:
        raise ValueError("Invalid detector box/expansion")
    crop = clip_original_bbox(xy,image.shape[1],image.shape[0])
    if crop is None:
        raise ValueError("Detection lies outside image")
    x0,y0,x1,y1 = crop
    offset = np.array([x0,y0],dtype=np.float32)
    result = dict(img=np.ascontiguousarray(image[y0:y1,x0:x1]),
                  bbox=(xy-np.tile(offset,2))[None])
    result = GetBBoxCenterScale(padding=1.25*bbox_expand)(result)
    result = TopdownAffine(input_size=(256,256))(result)
    # Match PoseDataPreprocessor(bgr_to_rgb=True, mean/std in 0..255).
    model = model.module if isinstance(model,torch.nn.DataParallel) else model
    tensor = torch.from_numpy(result["img"][:,:,::-1].transpose(2,0,1).copy()).unsqueeze(0).to(device=device,dtype=torch.float32)
    mean = tensor.new_tensor([123.675,116.28,103.53]).view(1,3,1,1)
    std = tensor.new_tensor([58.395,57.12,57.375]).view(1,3,1,1)
    tensor = (tensor-mean)/std
    sample = PoseDataSample(metainfo={"flip_indices":[0,2,1,3]})
    with torch.inference_mode():
        feats = [model.extract_feat(tensor),model.extract_feat(tensor.flip(-1))]
        predictions = model.head.predict(feats,[sample],test_cfg=dict(flip_test=True))
    pred = predictions[0]
    coords = np.asarray(pred.keypoints,dtype=np.float32).reshape(1,4,2)
    scores = np.asarray(pred.keypoint_scores,dtype=np.float32).reshape(1,4,1)
    coords = coords/np.asarray(result["input_size"],dtype=np.float32)*result["input_scale"] + result["input_center"] - .5*result["input_scale"] + offset
    if not np.isfinite(coords).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite SimCC output")
    return coords,scores
