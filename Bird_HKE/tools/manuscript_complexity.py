#!/usr/bin/env python3
"""Profile the ten final BirdGaze architectures using the video-evaluation records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'Bird_HKE'
sys.path[:0] = [str(PROJECT), str(ROOT)]

import torch
import yaml

from manuscript_complexity_ops import OperationAudit, PROFILER_DOT_OPS, tensor_list
from manuscript_complexity_outputs import write_outputs
from model_paths import ROOT_ENV, SCENARIOS, run_directory, run_relative, trained_models_root
from tools.external_video_inference import EXTERNAL_VIDEO_MODELS, build_external_model
from tools.prepare_video_evaluation import ConfigLoader, sha256


MODELS = {
    'hrnet-w32': ('HRNet-W32', 'hrnet_w32_birdgaze_{scenario}'),
    'vhr-birdpose': ('VHR-BirdPose', 'vhr_b_{scenario}'),
    'vitpose-b': ('ViTPose-B', 'vitpose_b_{scenario}'),
    'rtmpose-m': ('RTMPose-M', 'rtmpose_m_{scenario}'),
    'posebh-b': ('PoseBH-B', 'posebh_b_{scenario}'),
    'hrnet-gau-simcc': ('HRNet-GAU-SimCC', 'supplemental_local_structured_{scenario}'),
    'hr-mambavision-structured': ('HR-MambaVision', 'supplemental_vision_structured_{scenario}'),
    'hr-mambavit-structured': ('HR-MambaViT', 'supplemental_vit_structured_{scenario}'),
    'hr-mamba-sum-structured': ('HR-Mamba (Sum)', 'supplemental_sum_structured_{scenario}'),
    'hr-mamba-cg-structured': ('HR-Mamba (Concat-Gate)', 'supplemental_cg_structured_{scenario}'),
}
ADDITIONAL_MMPPOSE_MODELS = {'rtmpose-l', 'hrformer-b', 'hrvmamba-base'}
AUX_STRUCTURED = ('head.local_aux.', 'head.global_aux.')
AUX_POSEBH = ('proto_deconvs.', 'proto_neck.', 'proto_head.')
DEFAULT_BATCH = PROJECT / 'videos_experiments/quantitative_evaluation/20261201_024000'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def display_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def scenario_signature(path):
    data = yaml.load(path.read_text(encoding='utf-8-sig'), Loader=ConfigLoader)
    return {
        'model': {key: value for key, value in data['MODEL'].items()
                  if key not in ('PRETRAINED', 'INIT_WEIGHTS', 'TAG_PER_JOINT')},
        'uncertainty': {'ENABLED': False},
        'evaluated_uncertainty_enabled': bool(data.get('UNCERTAINTY', {}).get('ENABLED')),
        'configured_flip_test': data['TEST']['FLIP_TEST'],
    }


def evidence(batch, model_id, scenario, metadata):
    _, stem = MODELS[model_id]
    configs = {s: batch / 'configs' / f'{stem.format(scenario=s)}.yaml' for s in SCENARIOS}
    path = configs[scenario]
    signatures = {s: scenario_signature(p) for s, p in configs.items()}
    def profile_signature(signature):
        return {key: value for key, value in signature.items()
                if key != 'evaluated_uncertainty_enabled'}

    metadata.update(
        evaluation_config=display_path(path),
        evaluation_config_sha256=sha256(path),
        scenario_signatures={
            s: {'path': display_path(p), 'sha256': sha256(p),
                'signature': signatures[s],
                'matches_profiled_scenario': profile_signature(signatures[s]) ==
                profile_signature(signatures[scenario])}
            for s, p in configs.items()},
        model_config=signatures[scenario],
    )
    if not all(entry['matches_profiled_scenario'] for entry in metadata['scenario_signatures'].values()):
        logging.warning('%s uses differing scenario settings; see the recorded signatures', model_id)
    structured = stem.startswith('supplemental_')
    if structured:
        receipt = read_json(batch / 'additional_dashboard_runs.json')[f'{model_id}/{scenario}/seed_2026']
        if not receipt['completed_videos'] or sha256(path) != receipt['config_sha256']:
            raise ValueError(f'Unverified supplemental evaluation config: {path}')
        checkpoint_path, digest = receipt['checkpoint'], receipt['checkpoint_sha256']
        metadata['evaluation_record'] = receipt
    else:
        manifest = read_json(batch / 'checkpoint_manifest.json')
        record, = (r for r in manifest if (r['model'], r['scenario'], r['seed']) ==
                   (model_id, scenario, 2026))
        for filename, expected in record.get('validated_source_sha256', {}).items():
            # Historical trainer/dependency hashes remain in the manifest. For
            # inference, verify model code and the shared transformer directly.
            if filename.endswith(('/model.py', '/transformer.py')) and sha256(ROOT / filename) != expected:
                raise ValueError(f'Current inference implementation differs: {filename}')
        checkpoint_path = record['inference_checkpoint']
        if checkpoint_path == record['original_checkpoint']:
            digest = record['original_sha256']
        else:
            digest = record['inference_sha256']
        metadata['evaluation_record'] = record
    configured = Path(checkpoint_path)
    local = run_directory(model_id, scenario) / configured.name
    checkpoint = local if local.is_file() else configured
    metadata.update(recorded_checkpoint=checkpoint_path, checkpoint=display_path(checkpoint),
                    checkpoint_expected_sha256=digest)
    return path, checkpoint, digest


def build(model_id, path, checkpoint, digest, allow_missing, metadata):
    from profile_model_complexity import _load_config
    from models import get_pose_net
    cfg = _load_config(path, [])
    structured = bool(cfg.MODEL.STRUCTURED.ENABLED)
    external = model_id in EXTERNAL_VIDEO_MODELS
    if structured != MODELS[model_id][1].startswith('supplemental_'):
        raise ValueError('Wrong structured/native evaluation config')
    if external and cfg.MODEL.NAME != model_id:
        raise ValueError(f'Wrong external model in {path}')
    evaluated_uq = bool(cfg.UNCERTAINTY.ENABLED)
    # A present checkpoint is first validated against the original evaluated
    # model, including its recorded uncertainty modules if any.
    construction_cfg = cfg if checkpoint.is_file() else _load_config(
        path, ['UNCERTAINTY.ENABLED', 'False'])
    model = (build_external_model(model_id) if external
             else get_pose_net(construction_cfg, is_train=False))
    width, height = map(int, cfg.MODEL.IMAGE_SIZE)
    if cfg.MODEL.NUM_JOINTS != 4:
        raise ValueError('Evaluation configuration must predict four landmarks')
    if external and model_id == 'rtmpose-m':
        if tuple(model.head.input_size) != (width, height) or model.head.out_channels != 4:
            raise ValueError('Built RTMPose head does not match the evaluation configuration')
    # The native heatmap video path does a single forward. The structured
    # adapter and RTMPose video adapter perform the recorded flip test.
    actual_flip = model_id == 'rtmpose-m' or (structured and bool(cfg.TEST.FLIP_TEST))
    metadata.update(input_shape=[1, 3, height, width], landmarks=4,
                    configured_flip_test=bool(cfg.TEST.FLIP_TEST),
                    evaluated_uncertainty_enabled=evaluated_uq,
                    profiled_uncertainty_enabled=False,
                    video_network_forwards=2 if actual_flip else 1,
                    model_class=f'{type(model).__module__}.{type(model).__qualname__}',
                    dataset_color_rgb=(bool(cfg.DATASET.COLOR_RGB) if not external
                                       else model_id == 'rtmpose-m'))
    if (width, height) != (256, 256):
        logging.warning('%s evaluates at %sx%s; retaining recorded dimensions', model_id, width, height)
    if not checkpoint.is_file():
        if not allow_missing:
            raise FileNotFoundError(f'Final evaluated checkpoint missing: {checkpoint}')
        logging.warning('%s: using the recorded architecture with initialized weights', model_id)
        metadata['checkpoint_loaded'] = False
        return model
    actual = sha256(checkpoint)
    metadata['checkpoint_actual_sha256'] = actual
    if actual != digest:
        raise ValueError(f'Checkpoint SHA-256 disagrees with evaluation record: {checkpoint}')
    if model_id == 'rtmpose-m':
        from tools.rtmpose_video import load_rtmpose_state
        state = load_rtmpose_state(checkpoint)
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    if evaluated_uq:
        if model.probabilistic_output is None:
            raise ValueError('Evaluated config enables uncertainty but model has no uncertainty branch')
        model.probabilistic_output = None
        model.uncertainty_enabled = False
    metadata['checkpoint_loaded'] = True
    return model


def parameters(model, model_id, visits):
    rows = defaultdict(Counter)
    frozen = {}
    aux = AUX_STRUCTURED if model_id in MODELS and MODELS[model_id][1].startswith('supplemental_') else ()
    supervision = AUX_POSEBH if model_id == 'posebh-b' else aux
    for name, param in model.named_parameters(remove_duplicate=True):
        count = param.numel()
        parts = name.split('.')
        component = '.'.join(parts[:2]) if parts[0] == 'head' and len(parts) > 2 else parts[0]
        row = rows[component]
        row['total'] += count
        row['trainable' if param.requires_grad else 'frozen'] += count
        parent = name.rpartition('.')[0]
        if name.startswith(supervision):
            row['supervision_head'] += count
        if name.startswith(aux):
            if visits.get(parent):
                raise ValueError(f'Training-only head executed in eval mode: {parent}')
            row['training_only'] += count
            row['training_only_trainable'] += count if param.requires_grad else 0
        if not param.requires_grad:
            frozen[name] = count
    totals = sum(rows.values(), Counter())
    direct = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if totals['trainable'] != direct or totals['total'] != direct + totals['frozen']:
        raise RuntimeError('Parameter totals do not reconcile')
    return {'total': totals['total'], 'trainable': direct, 'frozen': totals['frozen'],
            'training_only': totals['training_only'],
            'training_only_trainable': totals['training_only_trainable'],
            'supervision_head': totals['supervision_head'],
            'frozen_tensors': frozen, 'by_component': dict(rows)}


def pose_forward(model, model_id, tensor):
    if model_id == 'rtmpose-m' or model_id in ADDITIONAL_MMPPOSE_MODELS:
        # The pinned head's predict path calls forward for each branch, then
        # flips/averages the logits and decodes. This is one network branch.
        return model.head(model.extract_feat(tensor))
    return model(tensor)


def validate_output(model_id, result):
    if model_id == 'rtmpose-m' or model_id in ADDITIONAL_MMPPOSE_MODELS:
        pose = (result,) if torch.is_tensor(result) else result
    elif isinstance(result, dict):
        if 'simcc_x' in result:
            pose = (result['simcc_x'], result['simcc_y'])
        else:
            pose = (result['location_logits'],)
    elif model_id == 'posebh-b':
        pose = (result[0],)
    else:
        pose = (result,)
    if any(t.shape[:2] != (1, 4) or t.dtype != torch.float32 or not torch.isfinite(t).all()
           for t in pose):
        raise ValueError('Expected finite FP32 outputs for four landmarks')
    return [list(t.shape) for t in tensor_list(result)]


def profile(model, model_id, device, metadata, result):
    model = model.to(device=device, dtype=torch.float32).eval()
    generator = torch.Generator().manual_seed(2026)
    dummy = torch.randn(metadata['input_shape'], generator=generator, dtype=torch.float32).to(device)
    if getattr(model, 'uncertainty_enabled', False) or any(
            name.startswith('probabilistic_output.') for name, _ in model.named_parameters()):
        raise RuntimeError('Uncertainty modules must be absent from the pose complexity profile')
    audit = OperationAudit()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        with audit.instrument(model), audit:
            outputs = pose_forward(model, model_id, dummy)
        result['output_shapes'] = validate_output(model_id, outputs)
        del outputs
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    with_flops=True, record_shapes=True) as profiler:
            pose_forward(model, model_id, dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    result['parameters'] = parameters(model, model_id, audit.visits)
    result['operations'] = [
        dict(module=module, operation=op, disposition=disposition, **counts,
             flops=2 * counts['macs'] + counts['scalar_flops'])
        for (module, op, disposition), counts in sorted(audit.rows.items())
    ]
    result['unsupported_operations'] = dict(audit.unsupported)
    result['selective_scans'] = audit.scans
    result['hrvmamba_kernels'] = audit.hrvmamba_kernels
    actual_scans = [tuple(s[k] for k in ('module', 'batch', 'length', 'channels', 'states'))
                    for s in audit.scans]
    result['scan_dimensions_match_module_hooks'] = actual_scans == audit.expected_scans
    result['scan_module_hook_observations'] = audit.expected_scans
    raw_counts = Counter()
    zero_raw = Counter()
    for event in profiler.key_averages():
        if event.flops:
            raw_counts[event.key] += event.flops
        else:
            zero_raw[event.key] += event.count
    comparable = Counter(conv2d=raw_counts['aten::conv2d'])
    for event in profiler.events():
        if not event.flops or event.key not in PROFILER_DOT_OPS:
            continue
        parent = event.cpu_parent
        while parent is not None and parent.key != 'aten::scaled_dot_product_attention':
            parent = parent.cpu_parent
        comparable['sdpa' if parent else 'gemm'] += event.flops
    matches = {
        op: {'audited_flops': audit.raw_comparable_flops[op],
             'raw_profiler_flops': comparable[op],
             'difference': audit.raw_comparable_flops[op] - comparable[op]}
        for op in sorted(audit.raw_comparable_flops.keys() | comparable.keys())
    }
    result['pytorch_profiler'] = {
        'raw_flops': sum(raw_counts.values()), 'raw_flops_by_operator': dict(raw_counts),
        'operators_without_raw_estimates': dict(zero_raw), 'common_dot_operator_checks': matches,
        'raw_profiler_activity': 'CPU operator events for the executed model device',
    }
    disagreements = {op: check['difference'] for op, check in matches.items()
                     if check['difference']
                     and not (op == 'sdpa' and check['raw_profiler_flops'] == 0)}
    if disagreements:
        raise RuntimeError(f'Unexplained PyTorch dot-product discrepancies: {disagreements}')
    if audit.unsupported:
        raise RuntimeError(f'Unaccounted operators: {dict(audit.unsupported)}')
    if not result['scan_dimensions_match_module_hooks']:
        raise RuntimeError('Observed selective scans differ from Mamba module visits')
    if model_id == 'hrvmamba-base':
        counts = Counter(k['kernel'] for k in audit.hrvmamba_kernels)
        expected = len(audit.expected_scans)
        if not expected or any(counts[k] != expected for k in ('dcnv4', 'cross_scan', 'cross_merge')):
            raise RuntimeError(f'HRVMamba custom kernel coverage mismatch: {counts}; expected {expected} each')
        # All three custom operators must be recorded for each observed SS2D.
        for module, _, _, _, _ in audit.expected_scans:
            if sum(k['module'] == module and k['kernel'] == 'cross_scan' for k in audit.hrvmamba_kernels) != 1 or \
                    sum(k['module'] == module and k['kernel'] == 'cross_merge' for k in audit.hrvmamba_kernels) != 1 or \
                    sum(k['module'].startswith(module + '.') and k['kernel'] == 'dcnv4' for k in audit.hrvmamba_kernels) != 1:
                raise RuntimeError(f'Incomplete HRVMamba custom operator coverage at {module}')
    result['macs'] = sum(row['macs'] for row in result['operations'])
    result['scalar_flops'] = sum(row['scalar_flops'] for row in result['operations'])
    result['flops'] = 2 * result['macs'] + result['scalar_flops']
    forwards = metadata.get('video_network_forwards')
    result['video_forward_only_macs'] = result['macs'] * forwards if forwards is not None else None
    result['video_forward_only_flops'] = result['flops'] * forwards if forwards is not None else None


def archived_results(batch, model_id, scenario, result):
    metadata = result['metadata']
    # Compare like-for-like archived graphs. FD VHR used uncertainty in the
    # final evaluation. Its OS/CS archives independently verify the UQ-off graph.
    comparable_scenarios = [
        s for s, entry in metadata['scenario_signatures'].items()
        if entry['matches_profiled_scenario'] and not entry['signature']['evaluated_uncertainty_enabled']
    ]
    selected = list(dict.fromkeys([scenario, *comparable_scenarios]))
    reference = []
    for source in selected:
        folder = batch / 'results' / run_relative(model_id, source)
        paths = sorted(folder.glob('*/model_stats.json'))
        observations = set()
        for path in paths:
            archive = read_json(path)
            if 'parameters' not in archive or 'compute' not in archive:
                raise ValueError(f'Invalid legacy complexity record: {path}')
            observations.add((archive['parameters']['trainable'], archive['compute']['macs'],
                              archive['compute']['flops']))
        if not observations:
            continue
        if len(observations) != 1:
            raise ValueError(f'Inconsistent legacy complexity records in {folder}')
        trainable, macs, flops = observations.pop()
        same_graph = source in comparable_scenarios
        aux = result['parameters']['training_only_trainable']
        expected = result['parameters']['trainable'] - aux
        if same_graph and expected != trainable:
            raise ValueError(f'Parameters differ from archived inference-model record: {folder}')
        reference.append(dict(scenario=source, stats_files=[display_path(path) for path in paths],
                              same_graph=same_graph, trainable_parameters=trainable,
                              legacy_macs=macs, legacy_flops=flops))
    result['archived_video_complexity'] = reference


def environment(device, args):
    git = lambda *cmd: subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()
    versions = {}
    for package in ('torch', 'torchvision', 'mamba-ssm', 'causal-conv1d', 'triton',
                    'timm', 'mmcv', 'mmengine', 'einops', 'fvcore', 'numpy', 'yacs'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(git_commit=git('rev-parse', 'HEAD'), git_status=git('status', '--short'),
                python=sys.version, python_executable=sys.executable, platform=platform.platform(),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                versions=versions, command=[sys.executable, *sys.argv],
                source_sha256={display_path(p): sha256(p) for p in
                               Path(__file__).resolve().parent.glob('manuscript_complexity*.py')},
                checkpoint_root=str(trained_models_root()), checkpoint_root_env=ROOT_ENV,
                scenario=args.scenario, seed=2026)


def main():
    from profile_model_complexity import _select_device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=DEFAULT_BATCH,
                        help='Final quantitative evaluation directory containing configs and manifests')
    parser.add_argument('--scenario', choices=SCENARIOS, default='FD')
    parser.add_argument('--model', action='append', choices=MODELS,
                        help='Repeat to profile a subset of the ten models')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'model_complexity')
    parser.add_argument('--allow-missing-checkpoints', action='store_true',
                        help='Measure with initialized weights if an evaluated checkpoint is absent; mark the row provisional')
    args = parser.parse_args()
    args.batch = args.batch.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(args.output_dir / 'model_complexity.log',
                                                      mode='w', encoding='utf-8')])
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = _select_device(args.device)
    records = []
    provenance = environment(device, args)
    for model_id in dict.fromkeys(args.model or MODELS):
        result = dict(id=model_id, model=MODELS[model_id][0], metadata={})
        metadata = result['metadata']
        logging.info('Profiling %s', result['model'])
        model = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                path, checkpoint, digest = evidence(args.batch, model_id, args.scenario, metadata)
                model = build(model_id, path, checkpoint, digest, args.allow_missing_checkpoints, metadata)
                profile(model, model_id, device, metadata, result)
                archived_results(args.batch, model_id, args.scenario, result)
                result['status'] = 'verified' if metadata['checkpoint_loaded'] else 'provisional'
                logging.info('%s %s trainable=%d MACs=%d FLOPs=%d',
                             result['model'], result['status'], result['parameters']['trainable'],
                             result['macs'], result['flops'])
            except Exception as exc:
                result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                logging.exception('%s failed', result['model'])
        result['warnings'] = sorted({str(warning.message).strip() for warning in caught})
        for warning in result['warnings']:
            logging.warning('%s: %s', result['model'], warning)
        records.append(result)
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    write_outputs(args.output_dir, provenance, records)
    return int(any(record['status'] == 'failed' for record in records))


if __name__ == '__main__':
    raise SystemExit(main())
