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
    args = parser.parse_args()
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
    from mmengine.registry import init_default_scope
    from mmpose.registry import MODELS
    path = ROOT / ".external_pose_sources/rtmpose/projects/rtmpose/rtmpose/animal_2d_keypoint/rtmpose-m_8xb64-210e_ap10k-256x256.py"
    conf = Config.fromfile(path).model
    conf.type = "BirdGazeRTMPoseEstimator"
    conf.backbone._scope_ = "mmpose"
    conf.backbone.type = "CSPNeXt"
    conf.backbone.init_cfg = None
    conf.backbone.norm_cfg = dict(type="BN")
    conf.head.out_channels = 4
    init_default_scope("mmpose")
    model = MODELS.build(conf).to(device).eval()
    with torch.inference_mode():
        x, y = model(torch.zeros(1, 3, 256, 256, device=device), mode="tensor")
        assert x.shape == y.shape == (1, 4, 512), (x.shape, y.shape)
        assert torch.isfinite(x).all().item() and torch.isfinite(y).all().item()
    torch.cuda.synchronize(device)
    print("RTMPose-M SimCC CUDA forward: PASS on", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
