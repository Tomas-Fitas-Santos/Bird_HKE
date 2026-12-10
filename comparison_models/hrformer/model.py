"""Load the authors' pose HRFormer with compatibility imports for MMCV 2."""
from copy import deepcopy
from importlib.machinery import ModuleSpec
from runpy import run_path
import sys
from types import ModuleType

from comparison_models.additional_baselines import BASELINES


def register_backbone():
    spec = BASELINES['hrformer-b']
    path = spec.checkout / 'pose/mmpose/models/backbones/hrt.py'
    package_name = __package__ + '._upstream'
    name = package_name + '.hrt'
    existing = sys.modules.get(name)
    if existing is not None:
        return existing.HRT
    package = ModuleType(package_name)
    package.__path__ = [str(path.parent)]
    package.__spec__ = ModuleSpec(package_name, loader=None, is_package=True)
    sys.modules[package_name] = package
    source = path.read_text(encoding='utf-8')
    # Migrate imports removed by MMCV 2. The backbone, its weight
    # initialization, and all attention / window operations run upstream code.
    replacement = {
        '    constant_init,\n    kaiming_init,\n    normal_init,\n': '',
        'from mmcv.runner import load_checkpoint\n':
            'from mmengine.model import constant_init, kaiming_init, normal_init\n'
            'from mmengine.runner import load_checkpoint\n',
        'from mmcv.runner.checkpoint import load_state_dict\n':
            'from mmengine.runner.checkpoint import load_state_dict\n',
        'from mmcv.utils.parrots_wrapper import _BatchNorm\n':
            'from torch.nn.modules.batchnorm import _BatchNorm\n',
        'from ..builder import BACKBONES\n': 'from mmpose.registry import MODELS as BACKBONES\n',
    }
    for old, new in replacement.items():
        if source.count(old) != 1:
            raise RuntimeError(f'Unexpected upstream HRFormer import: {old.strip()}')
        source = source.replace(old, new)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = package_name
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), 'exec'), module.__dict__)
    except Exception:
        del sys.modules[name]
        raise
    return module.HRT


def model_config():
    spec = BASELINES['hrformer-b']
    official = run_path(str(spec.checkout / spec.source_config))
    model = official['model']
    backbone = deepcopy(model['backbone'])
    head = model['keypoint_head']
    normalize = next(x for x in official['train_pipeline'] if x['type'] == 'NormalizeTensor')
    return dict(
        type='BirdGazeRTMPoseEstimator',
        data_preprocessor=dict(type='PoseDataPreprocessor', bgr_to_rgb=True,
                               mean=[255 * x for x in normalize['mean']],
                               std=[255 * x for x in normalize['std']]),
        backbone=backbone,
        head=dict(type='HeatmapHead', in_channels=head['in_channels'], out_channels=4,
                  deconv_out_channels=None,
                  final_layer=dict(kernel_size=head['extra']['final_conv_kernel']),
                  loss=dict(type='KeypointMSELoss', use_target_weight=True),
                  decoder=dict(type='MSRAHeatmap', input_size=(256, 256),
                               heatmap_size=(64, 64), sigma=2)),
        test_cfg=dict(flip_test=model['test_cfg']['flip_test'], flip_mode='heatmap',
                      shift_heatmap=model['test_cfg']['shift_heatmap']),
    )
