"""Import the authors' HRVMamba pose backbone without replacing the MMPose runtime."""
from copy import deepcopy
from importlib import import_module
from runpy import run_path
import sys
from types import ModuleType, SimpleNamespace

from comparison_models.additional_baselines import BASELINES



def register_runtime_hook():
    """Preserve the RNG checkpoint protocol without forcing the kernel policy."""
    import torch
    from mmengine.registry import HOOKS
    from comparison_models.common.additional_fd_protocol import BirdGazeFDRNGCheckpointHook

    if 'HRVMambaRNGCheckpointHook' in HOOKS.module_dict:
        return

    @HOOKS.register_module()
    class HRVMambaRNGCheckpointHook(BirdGazeFDRNGCheckpointHook):
        def before_run(self, runner):
            # Preserve the shared numerical policy except for determinism,
            # which is explicitly selected by the HRVMamba config/benchmark.
            deterministic = bool(runner.cfg.randomness.deterministic)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = deterministic
            torch.use_deterministic_algorithms(deterministic, warn_only=False)

        def before_train(self, runner):
            expected = bool(runner.cfg.randomness.deterministic)
            actual = torch.are_deterministic_algorithms_enabled()
            if actual != expected or torch.backends.cudnn.deterministic != expected:
                raise RuntimeError(f'HRVMamba runtime determinism mismatch: expected {expected}')
            runner.logger.info(f'HRVMamba CUDA determinism verified: {actual}')


def register_backbone():
    import torch  # Load the PyTorch libraries before its CUDA extensions.
    import DCNv4
    import selective_scan_cuda_oflex
    from mmpose.models.backbones import hrnet, utils

    if not torch.cuda.is_available():
        raise RuntimeError('HRVMamba requires a CUDA device')
    if not callable(DCNv4.DCNv4) or not callable(selective_scan_cuda_oflex.fwd):
        raise RuntimeError('Install the official HRVMamba CUDA extensions')
    spec = BASELINES['hrvmamba-base']
    source = spec.checkout / 'pose_estimation/mmpose/models/backbones'
    package_name = __package__ + '._upstream'
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(source)]
        sys.modules[package_name] = package
        # The pinned OpenMMLab HRNet implementation is identical to the fork's.
        # Aliasing it also avoids registering the same HRNet class twice.
        sys.modules[package_name + '.hrnet'] = hrnet
        sys.modules[package_name + '.utils'] = utils
    upstream = import_module(package_name + '.hrvmamba')
    if upstream.DCNv4 is DCNv4:
        class SpatialDCNv4(DCNv4.DCNv4):
            def forward(self, image):
                # The pose source supplies NHWC, while the shipped DCNv4
                # Python wrapper expects flattened spatial tokens and H/W.
                batch, height, width, channels = image.shape
                tokens = image.reshape(batch, height * width, channels).contiguous()
                output = super().forward(tokens, shape=(height, width))
                return output.reshape(batch, height, width, channels)

        upstream.DCNv4 = SimpleNamespace(DCNv4=SpatialDCNv4)
    scan = import_module(package_name + '.csms6s_new')
    cross_scan = import_module(package_name + '.csm_triton_new')
    if not scan.WITH_SELECTIVESCAN_OFLEX or not cross_scan.WITH_TRITON:
        raise RuntimeError('HRVMamba requires OFlex selective scan and Triton cross scan')
    return upstream.HRVmamba


def model_config():
    spec = BASELINES['hrvmamba-base']
    reference = run_path(str(spec.checkout / spec.source_config))
    model = deepcopy(reference['model'])
    model['type'] = 'BirdGazeRTMPoseEstimator'
    # Removing this override retains the official constructor's scratch initializer.
    del model['backbone']['init_cfg']
    model['head'].update(out_channels=4)
    model['head']['decoder'].update(input_size=(256, 256), heatmap_size=(64, 64))
    return model


def verify_oflex_backward():
    """Exercise all scan inputs with a nonzero state signal in native FP16."""
    import torch

    register_backbone()
    scan = import_module(__package__ + '._upstream.csms6s_new')

    def make(shape, value, dtype=torch.float16):
        return torch.full(shape, value, dtype=dtype, device='cuda', requires_grad=True)

    u = make((2, 16, 8), 0.5)
    delta = make((2, 16, 8), 0.1)
    a = make((16, 1), -0.5, torch.float32)
    b = make((2, 4, 1, 8), 0.2)
    c = make((2, 4, 1, 8), 0.3)
    skip = make((16,), 0.25, torch.float32)
    bias = make((16,), -0.1, torch.float32)
    output = scan.selective_scan_fn(u, delta, a, b, c, skip, bias, True, backend='oflex')
    if not torch.isfinite(output).all():
        raise FloatingPointError('Nonfinite OFlex FP16 forward')
    output.sum().backward()
    for name, tensor in zip(('input', 'delta', 'A', 'B', 'C', 'D', 'delta bias'),
                            (u, delta, a, b, c, skip, bias)):
        gradient = tensor.grad
        if gradient is None or not torch.isfinite(gradient).all() or not gradient.any():
            raise FloatingPointError(f'Missing finite nonzero OFlex FP16 gradient for {name}')
    print('Official OFlex FP16 forward and backward: PASS', flush=True)
