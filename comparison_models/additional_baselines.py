"""FD-only additional baselines, with stable paths for the original runs."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import subprocess

from model_paths import REPO_ROOT, trained_models_root


@dataclass(frozen=True)
class Baseline:
    name: str
    package: str
    upstream: str
    revision: str
    source_config: str
    environment_variable: str
    setup_script: str

    @property
    def isolated(self):
        return self.package != 'hrformer'

    @property
    def environment_marker(self):
        if not self.isolated:
            return 'rtmpose'
        return f"{self.package.replace('_', '-')}-runtime"

    @property
    def checkout(self):
        return REPO_ROOT / '.external_pose_sources' / self.package_source

    @property
    def package_source(self):
        return {'rtmpose_l': 'rtmpose'}.get(self.package, self.package)

    @property
    def config(self):
        return REPO_ROOT / 'comparison_models' / self.package / 'fd.py'

    def run_dir(self):
        root = trained_models_root()
        path = (root / 'External_Baselines' / self.name / 'FD' / 'seed_2026').resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Checkpoint path escapes trained-model root: {path}')
        return path

    def verify_source(self):
        revision = subprocess.check_output(
            ['git', '-C', str(self.checkout), 'rev-parse', 'HEAD'], text=True).strip()
        # Check the imported code and reference config. Windows may have
        # converted checkout line endings, and upstream tracks bytecode.
        backbone_dir = {
            'hrvmamba': 'pose_estimation/mmpose/models/backbones',
            'hrformer': 'pose/mmpose/models/backbones',
        }.get(self.package)
        paths = [self.source_config]
        if backbone_dir:
            paths.append(backbone_dir)
        tracked_changes = subprocess.check_output(
            ['git', '-C', str(self.checkout), '-c', 'core.autocrlf=true',
             '-c', 'core.filemode=false', 'diff', '--name-only', 'HEAD', '--',
             *paths, ':(exclude,glob)**/__pycache__/**'], text=True).strip()
        if revision != self.revision or tracked_changes:
            raise RuntimeError(f'{self.name} requires the clean pinned checkout {self.revision}')


BASELINES = {
    'rtmpose-l': Baseline(
        'RTMPose-L', 'rtmpose_l', 'https://github.com/open-mmlab/mmpose',
        '759b39c13fea6ba094afc1fa932f51dc1b11cbf9',
        'projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-l_8xb256-420e_coco-256x192.py',
        'RTMPOSE_L_ENV_PREFIX', 'setup_rtmpose_l.sh'),
    'hrvmamba-base': Baseline(
        'HRVMamba-Base', 'hrvmamba', 'https://github.com/zhanghao5201/HRVMamba',
        '7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2',
        'pose_estimation/configs/cocofinal/td-hm_hrvmamba_base_8xb32-210e_coco-256x192.py',
        'HRVMAMBA_ENV_PREFIX', 'setup_hrvmamba.sh'),
    'hrformer-b': Baseline(
        'HRFormer-B', 'hrformer', 'https://github.com/HRNet/HRFormer',
        '1245b88b5824fbd8cdb358b5ee909a4e537a2ef5',
        'pose/configs/top_down/hrt/coco/hrt_base_coco_256x192.py',
        'HRFORMER_ENV_PREFIX', 'setup_hrformer.sh'),
}


def load_inference_model(model_id, checkpoint, device='cpu'):
    """Build the training-configured network and strictly load its evaluated weights."""
    import torch

    from mmpose.registry import MODELS
    from mmpose.utils import register_all_modules
    from comparison_models.rtmpose import model as birdgaze_estimator  # noqa: F401

    spec = BASELINES[model_id]
    spec.verify_source()
    register_all_modules(init_default_scope=True)
    adapter = import_module(f'comparison_models.{spec.package}.model')
    if spec.package != 'rtmpose_l':
        adapter.register_backbone()
    model = MODELS.build(adapter.model_config())
    # Checkpoints from the trusted local MMEngine training path include RNG state.
    state = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', choices=BASELINES, required=True)
    print(BASELINES[parser.parse_args().run_dir].run_dir())
