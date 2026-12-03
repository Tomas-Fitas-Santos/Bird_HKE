"""Verify the shared environment with actual imports and GPU forwards.
No dataset or checkpoint is modified or required.
"""
from pathlib import Path
import argparse
import gc
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".external_pose_sources/rtmpose_birdgaze_overlay"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--mamba2", action="store_true",
                        help="Also test Mamba1/Mamba2 forward and backward; requires --gpu")
    args = parser.parse_args()
    if args.mamba2 and not args.gpu:
        parser.error("--mamba2 requires --gpu")
    import numpy as np
    import cv2
    import torch
    import mmcv
    import mmengine
    import mmpose
    import xtcocotools._mask
    import ultralytics
    from mmcv.ops import nms
    from comparison_models.vitpose.model import ViTPoseB
    from comparison_models.posebh.model import PoseBHBirdGazeB
    from comparison_models.rtmpose.model import BirdGazeRTMPoseEstimator
    from mmpose.models.backbones import CSPNeXt
    from mmpose.models.heads import RTMCCHead
    assert np.__version__ == "1.26.4"
    assert cv2.__version__.startswith("4.11.")
    assert torch.__version__ == "2.7.0+cu128"
    assert mmcv.__version__ == "2.2.0"
    assert mmengine.__version__ == "0.10.7"
    expected = ROOT / ".external_pose_sources/rtmpose_birdgaze_overlay/mmpose"
    assert Path(mmpose.__file__).resolve().parent == expected.resolve(), mmpose.__file__
    print("Unified RTMPose, ViTPose, PoseBH and YOLO imports: PASS")
    if not args.gpu:
        return
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    if args.mamba2:
        verify_mamba(device)
    boxes = torch.tensor([[0., 0., 20., 20.], [1., 1., 21., 21.]], device=device)
    scores = torch.tensor([.9, .8], device=device)
    _, keep = nms(boxes, scores, .5)
    assert len(keep) == 1
    print("MMCV CUDA NMS: PASS")
    for cls in (ViTPoseB, PoseBHBirdGazeB):
        model = cls().to(device).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, 256, 256, device=device))
            heatmap = output[0] if isinstance(output, tuple) else output
            assert tuple(heatmap.shape) == (1, 4, 64, 64)
            assert torch.isfinite(heatmap).all().item()
        del model, output, heatmap
        gc.collect()
        torch.cuda.empty_cache()
        print(cls.__name__, "CUDA forward: PASS")
    # Same upstream architecture as the BirdGaze training config, without
    # dataset assertions or loading any trained weights.
    from mmengine.config import Config
    from mmpose.utils import register_all_modules
    from mmpose.registry import MODELS
    path = ROOT / ".external_pose_sources/rtmpose/projects/rtmpose/rtmpose/animal_2d_keypoint/rtmpose-m_8xb64-210e_ap10k-256x256.py"
    conf = Config.fromfile(path).model
    conf.type = "BirdGazeRTMPoseEstimator"
    conf.backbone._scope_ = "mmpose"
    conf.backbone.type = "CSPNeXt"
    conf.backbone.init_cfg = None
    conf.backbone.norm_cfg = dict(type="BN")
    conf.head.out_channels = 4
    register_all_modules(init_default_scope=True)
    model = MODELS.build(conf).to(device).eval()
    with torch.inference_mode():
        x, y = model(torch.zeros(1, 3, 256, 256, device=device), data_samples=None, mode="tensor")
        assert x.shape == y.shape == (1, 4, 512), (x.shape, y.shape)
        assert torch.isfinite(x).all().item() and torch.isfinite(y).all().item()
    torch.cuda.synchronize(device)
    print("RTMPose-M SimCC CUDA forward: PASS on", torch.cuda.get_device_name(0))
    del model, x, y
    gc.collect()
    torch.cuda.empty_cache()
    verify_native(device)


def verify_mamba(device):
    import torch
    import triton
    from mamba_ssm import Mamba, Mamba2

    print("Triton:", triton.__version__, flush=True)
    for cls in (Mamba, Mamba2):
        model = cls(d_model=64).to(device)
        x = torch.randn(2, 64, 64, device=device, requires_grad=True)
        y = model(x)
        assert torch.isfinite(y).all().item()
        y.square().mean().backward()
        torch.cuda.synchronize(device)
        assert x.grad is not None and torch.isfinite(x.grad).all().item()
        print(cls.__name__, "CUDA forward/backward: PASS", flush=True)
        del model, x, y
        gc.collect()
        torch.cuda.empty_cache()


def verify_native(device):
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "Bird_HKE"))
    from lib.config.default import _C, update_config
    from models import get_pose_net
    from model_paths import NATIVE_CONFIG_STEMS
    seen = set()
    for path in sorted((ROOT / "Bird_HKE/experiments").glob("*/*.yaml")):
        name = NATIVE_CONFIG_STEMS.get(path.stem)
        if not name or "OS" not in path.stem.split("_"):
            continue
        config = _C.clone()
        update_config(config, SimpleNamespace(cfg=str(path), opts=[], modelDir="", logDir=""))
        model = get_pose_net(config, is_train=False).to(device).eval()
        w, h = config.MODEL.IMAGE_SIZE
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, h, w, device=device))
            maps = output["location_logits"] if isinstance(output, dict) else output
            assert tuple(maps.shape[:2]) == (1, 4)
            assert maps.ndim == 4 and torch.isfinite(maps).all().item()
        torch.cuda.synchronize(device)
        print(name, "CUDA forward: PASS")
        seen.add(name)
        del model, maps, output
        gc.collect()
        torch.cuda.empty_cache()
    assert seen == set(NATIVE_CONFIG_STEMS.values()), f"Missing native model smoke tests: {seen}"


if __name__ == "__main__":
    main()
