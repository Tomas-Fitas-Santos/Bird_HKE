"""CSV, JSON, LaTeX and supplementary report for manuscript_complexity.py."""

from collections import Counter
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from shlex import join, quote
from tempfile import NamedTemporaryFile


METHODOLOGY = '''# Bird_HKE model complexity

## Measurement

The inputs are one FP32 tensor with shape [1, 3, 256, 256] for four bird-head
landmarks. The measured call uses evaluation mode with gradients, autocast,
and TF32 disabled. Input geometry comes from each saved video-evaluation
configuration. Uncertainty heads are disabled for all counts. VHR-BirdPose
FD was originally evaluated with its uncertainty branch enabled. The table
uses its pose-only graph, as requested, which matches the OS/CS settings.
Other included architectures already evaluate with uncertainty disabled.
Values in the table are for one network forward. The
verification JSON also gives the sum of network forwards per video crop
under the evaluated protocol, excluding flip averaging and decoding.
Structured models and RTMPose-M execute original and flipped branches.
The native HRNet-W32 and VHR-BirdPose video path calls the network once
even though the YAML enables flip test for image validation. The external
ViTPose-B and PoseBH-B video paths also execute once. Input channel order
has the same complexity for the evaluated RGB and BGR preprocessing paths.

The scope ends at raw pose-network outputs. It excludes detection, image
preprocessing, crop extraction, coordinate decoding, temporal filtering,
visualization and evaluation metrics. The evaluation graph of PoseBH-B
executes its prototype embedding branch even when video inference reads
only the heatmaps. Its branch compute is included and its prototype
buffer is excluded from parameter totals. Structured auxiliary heads are
kept in the constructed model for strict checkpoint loading and exact
training parameter counts. Forward hooks verify they did not execute.
Frozen parameters come from the model constructors and training recipes.
Each parameter object is counted once, with buffers excluded.

## Counting convention

GMAC and GFLOP use decimal billions. A dense dot-product or recurrence
multiply-accumulate is one MAC and two FLOPs, including the first
accumulate from zero. FLOPs also include estimated scalar arithmetic,
one unit for each listed elementary function or comparison. The scalar
estimates describe reference algorithms. GPU instructions, boundary
optimizations, quantization, kernel padding, memory traffic and latency
are outside this convention.

- Convolution and functional grouped convolution use output elements
  times the product of the weight dimensions after the output channel.
  The dense filter convention includes the nominal padded taps.
  Transposed convolution uses input elements times output channels per
  group times the kernel volume, including scatter taps at the boundary.
  Biases are separate scalar additions. Matrix contractions use the
  observed output elements and contracted dimension. Scalar adds, multiplies
  and reductions are also included when fusion is expressed elementwise.
- Unmasked fused scaled dot-product attention includes QK and AV products,
  one score scaling operation per score, and the stable softmax formula.
  Unfused attention and GAU are observed as their executed tensor operators,
  including the squared-ReLU GAU kernel, residuals and SimCC projections.
- Stable softmax uses 5 times the number of elements minus twice the
  number of rows for max, subtraction, exponential, sum and division.
  Batch normalization uses four scalar operations per affine element
  and two per channel. Layer normalization uses seven per affine element
  and two per row. Non-affine forms omit the corresponding affine work.
  L2 norm uses the square, sum and root, or two operations per input element.
- ReLU uses one comparison. Sigmoid uses four scalar operations, SiLU five,
  and exact GELU five with erf charged as one. Pointwise arithmetic and
  reductions use output sizes and actual reduction lengths. Uniform pool
  estimates use the nominal kernel including padding. Bilinear/bicubic
  kernels count interpolation of sample values and exclude coordinate
  arithmetic. The sort estimate uses n times ceil(log2(row width))
  comparisons and is independent of the actual kernel. Zero-cost data
  rearrangement, indexing, allocation, copies, flips, padding, assignments
  and nearest-neighbor sampling are itemized in the verification JSON.
- Dispatch intercepts standard Mamba projections separately, including
  the linear and direct matrix multiplication calls in the fused autograd
  path. Its causal depthwise CUDA convolution is counted from the
  observed input and weight as B*L*D*K MACs plus optional bias and
  SiLU. MambaVision's two same-padded depthwise convolutions and
  activations are observed as ATen operations. No module-level
  projection or convolution estimate is added over those calls.

## Selective scan

The CUDA entry point is observed without changing its inputs, outputs
or selected backend. Let T = B*L*D, with batch/windows B, sequence length
L and scan inner width D. Let N be the real state dimension from A.
For each element the real recurrence evaluates a = exp(dt*A),
b = dt*B*u, h = a*h + b and y = sum(C*h) + Dskip*u.
There are 2*T*N MACs for state updates and output reduction, plus T
when the D skip is present. There are 4*T*N separate scalar operations
for the three input multiplications and one exponential. Add T for a
delta bias, up to 3*T for thresholded softplus (comparison, exp and
log1p) and 6*T for the optional SiLU output gate and its multiplication.
The softplus count uses the normal branch for every element. Parallel
prefix-scan overhead, tile padding and the CUDA kernel's algebraic
reassociation of input-dependent B/C are outside this algorithmic
work estimate. Observed B/C layouts, per-call dimensions, gates, MACs
and scalar FLOPs are retained in the verification JSON. The same
formula applies for fused and separate Mamba scan calls.

A second observation derives the scan dimensions from registered module
visits before kernel execution. The comparison tests every invocation
for the correct module, B, L, D and N. Sum and Concat-Gate run separate
horizontal forward/reverse and vertical forward/reverse scans. The
former then adds three directional outputs into the first. The latter
normalizes directions, uses a projection and a softmax gate, and reduces
the gated products. These fusion operations are counted by the dispatcher.
MambaViT runs one row-major scan and attention in each hybrid block. MambaVision counts each windowed mixer call
at its actual window batch and state dimensions.

## Cross-validation and limitations

A separate PyTorch profiler forward (`with_flops=True`)
records raw estimates by operator. It primarily covers GEMMs and
2D convolution. The raw total can also include basic pointwise operators. The run uses
CPU-side operator events for the executed model device. The CUDA activity
trace is unnecessary for these shape-based estimates.
The verification JSON lists zero-estimate events, which may be
unaccounted arithmetic in the raw profiler, composite operator names
above profiled children, or data movement. The summed raw estimate
is retained without applying corrections to it. The final count comes
from the dispatch audit, where each execution is classified once. The
report compares the common dot products independently and itemizes
operator estimates outside the shared set. Unrecognized floating-point
operators fail the model and suppress its table numbers.

The primary row uses FD, seed 2026 by default. Archived per-video profiler
outputs provide an independent parameter check where available. Their
structured parameter totals are smaller by the intentionally stripped
auxiliary heads. The legacy profiler defined FLOPs as twice MACs, omitted
scalar operations, and added 9 MACs per state element for selective scan.
The present estimate separates two state/readout MACs from four scalar
operations per state element and puts SiLU and the output gate outside
the MAC subtotal. ViTPose-B's two deterministic bilinear interpolation
matrix products add 62,914,560 MACs that were absent from the legacy
module-hook estimate. The dispatch audit observes both products directly. Configuration signatures
from CS and OS are checked for resolution and architecture differences.
Checkpoint provenance is verified for the profiled scenario by matching
the saved evaluation SHA-256 and strictly loading the original weights.
When explicitly enabled, a missing checkpoint permits an initialized
model measurement, marked provisional throughout the outputs. A
checkpoint hash or state-dict mismatch fails the row even in that mode.
'''


SUMMARY_FIELDS = ('status', 'trainable_parameters', 'total_parameters', 'frozen_parameters',
                  'training_only_parameters', 'training_only_trainable_parameters',
                  'supervision_head_parameters', 'trainable_parameters_m', 'total_parameters_m',
                  'frozen_parameters_m', 'training_only_parameters_m',
                  'training_only_trainable_parameters_m', 'supervision_head_parameters_m',
                  'macs', 'scalar_flops', 'flops', 'gmacs', 'gflops',
                  'video_forwards', 'video_forward_only_macs', 'video_forward_only_flops', 'error')


def summary(record):
    row = {key: record[key] for key in ('id', 'model', 'status')}
    if record['status'] == 'failed':
        row['error'] = record['error']
        return row
    for key in ('trainable', 'total', 'frozen', 'training_only', 'training_only_trainable',
                'supervision_head'):
        label = f'{key}_parameters'
        row[label] = record['parameters'][key]
        row[f'{label}_m'] = row[label] / 1e6
    row.update({key: record[key] for key in ('macs', 'scalar_flops', 'flops',
                                             'video_forward_only_macs', 'video_forward_only_flops')})
    row.update(gmacs=row['macs'] / 1e9, gflops=row['flops'] / 1e9,
               video_forwards=record['metadata']['video_network_forwards'])
    return row


@contextmanager
def output_file(path, newline=None):
    temporary = NamedTemporaryFile(mode='w', encoding='utf-8', newline=newline,
                                   dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary as stream:
            yield stream
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path, value):
    with output_file(path) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_csv(path, fields, rows):
    with output_file(path, newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(folder, provenance, records):
    rows = [summary(record) for record in records]
    write_csv(folder / 'model_complexity_summary.csv', ('id', 'model', *SUMMARY_FIELDS), rows)
    write_json(folder / 'model_complexity_summary.json',
               {'environment': provenance, 'models': rows})
    write_json(folder / 'model_complexity_verification.json',
               {'environment': provenance, 'models': records})
    counts_by_component = []
    for record in records:
        prefix = {key: record[key] for key in ('id', 'model', 'status')}
        counts_by_component.extend(
            dict(prefix, kind='parameters', component=component, **counts)
            for component, counts in record.get('parameters', {}).get('by_component', {}).items())
        counts_by_component.extend(dict(prefix, kind='operation', component=row['module'],
                                        **{k: v for k, v in row.items() if k != 'module'})
                                   for row in record.get('operations', []))
    write_csv(folder / 'model_complexity_breakdown.csv',
              ('id', 'model', 'status', 'kind', 'component', 'total', 'trainable', 'frozen',
               'training_only', 'training_only_trainable', 'supervision_head', 'operation',
               'disposition', 'calls', 'macs', 'scalar_flops', 'flops'),
              counts_by_component)
    write_table(folder / 'model_complexity_table.tex', rows)
    write_report(folder / 'model_complexity_report.md', provenance, records, rows)


def formatted_metrics(row):
    if row['status'] == 'failed':
        return '---', '---', '---'
    return tuple(f"{row[key]:.2f}" for key in ('trainable_parameters_m', 'gflops', 'gmacs'))


def write_table(path, rows):
    lines = [r'% Requires \usepackage{booktabs}', r'\begin{table}[htbp]',
             r'\centering',
             r'\caption{Pose-network complexity per FP32 forward with uncertainty heads disabled.}',
             r'\label{tab:birdhke-complexity}', r'\begin{tabular}{lrrr}', r'\toprule',
             r'Model & Trainable Parameters (M) & GFLOPs & GMACs \\', r'\midrule']
    for row in rows:
        marker = r'$^{\dagger}$' if row['status'] == 'provisional' else ''
        lines.append(' & '.join((row['model'] + marker, *formatted_metrics(row))) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    if any(row['status'] == 'provisional' for row in rows):
        lines.append(r'\par\smallskip{\footnotesize $^{\dagger}$ Provisional configuration-based measurement. Evaluated checkpoint unavailable.}')
    lines.append(r'\end{table}')
    with output_file(path) as stream:
        stream.write('\n'.join(lines).rstrip() + '\n')


def write_report(path, provenance, records, rows):
    lines = [METHODOLOGY, '## Reproduction', '',
             'Run from the repository root in the verified unified runtime described in'
             ' [comparison_models/UNIFIED_RUNTIME.md](../comparison_models/UNIFIED_RUNTIME.md).'
             ' Point the trained-model root at the directory containing the evaluated weights.'
             ' The profiling run reads the saved video-evaluation manifests and configs.',
             '', '~~~sh',
             'BIRD_HKE_TRAINED_MODELS_ROOT=/path/to/trained_models '
             'python Bird_HKE/tools/manuscript_complexity.py --device cuda',
             '~~~', '',
             'Use the same command with the recorded arguments below to reproduce '
             'this particular run. The verified workflow requires all evaluated '
             'weights. Use --batch for a relocated evaluation directory and '
             'repeat --model to select individual rows.',
             '', '~~~sh',
             f"{provenance['checkpoint_root_env']}={quote(provenance['checkpoint_root'])} "
             + join(provenance['command']), '~~~', '',
             f"Git commit {provenance['git_commit']}. PyTorch {provenance['versions']['torch']}. "
             f"CUDA {provenance['cuda']}. Device {provenance['device_name']}. "
             f"Scenario {provenance['scenario']}, seed {provenance['seed']}.", '',
             '## Comparison', '',
             '| Model | Trainable Parameters (M) | GFLOPs | GMACs | Status |',
             '|---|---:|---:|---:|---|']
    for row in rows:
        lines.append('| ' + ' | '.join((row['model'], *formatted_metrics(row), row['status'])) + ' |')
    lines.extend(['', '## Per-model verification', ''])
    for record in records:
        meta = record['metadata']
        lines.extend([f"### {record['model']}", ''])
        if record['status'] == 'failed':
            lines.extend([f"Failed with {record['error']}", ''])
            continue
        p = record['parameters']
        raw = record['pytorch_profiler']
        common = raw['common_dot_operator_checks']
        extensions = Counter()
        for row in record['operations']:
            if row['flops']:
                extensions[row['operation']] += row['flops']
        standard_dots = {
            'aten::conv2d', 'aten::linear', 'aten::matmul', 'aten::mm',
            'aten::bmm', 'aten::addmm', 'aten::einsum',
        }
        for row in record['operations']:
            if row['operation'] in standard_dots:
                extensions[row['operation']] -= 2 * row['macs']
        discrepancies = {op: check['difference'] for op, check in common.items() if check['difference']}
        sdpa_omitted = (common.get('sdpa', {}).get('audited_flops', 0) > 0
                        and common['sdpa']['raw_profiler_flops'] == 0)
        lines.extend([
            f"- Evidence status {record['status']}. Input {meta['input_shape']}. "
            f"Network forwards per evaluated video crop {meta['video_network_forwards']}.",
            f"- Parameters {p['trainable']:,} trainable, {p['total']:,} total, {p['frozen']:,} frozen, "
            f"{p['training_only']:,} restricted to training, {p['supervision_head']:,} in identified supervision heads.",
            f"- Corrected total {record['macs']:,} MACs and {record['flops']:,} FLOPs, "
            f"including {record['scalar_flops']:,} separate scalar operations.",
            f"- PyTorch raw total {raw['raw_flops']:,} FLOPs. "
            f"Shared dot-product estimates differ by {sum(discrepancies.values()):,} FLOPs "
            f"(audit minus raw). Operator details {discrepancies if discrepancies else 'all agree'}.",
            '- Raw estimates by operator are ' + ', '.join(
                f'{name} {value:,}' for name, value in raw['raw_flops_by_operator'].items()) + '.',
            '- FLOPs outside the shared convolution and GEMM checks are ' + ', '.join(
                f'{name} {value:,}' for name, value in sorted(extensions.items()) if value > 0) + '.',
            f"- Unhandled audit operators {record['unsupported_operations'] or 'none'}. "
            f"Selective scan invocations {len(record['selective_scans'])}.",
        ])
        if sdpa_omitted:
            lines.append('- PyTorch exposed fused attention events without dot-product estimates. '
                         'The dispatcher adds both of those products from the query, key and value shapes.')
        for legacy in record.get('archived_video_complexity', []):
            relation = ('same pose graph' if legacy['same_graph']
                        else 'original graph with uncertainty enabled')
            lines.append(f"- Archived {legacy['scenario']} video profiler ({relation}) recorded "
                         f"{legacy['trainable_parameters']:,} trainable parameters, "
                         f"{legacy['legacy_macs']:,} MACs and {legacy['legacy_flops']:,} FLOPs.")
        if record['selective_scans']:
            lines.append('- Selective scans were observed as ' + ', '.join(
                f"{scan['module']} [B={scan['batch']}, L={scan['length']}, "
                f"D={scan['channels']}, N={scan['states']}]"
                for scan in record['selective_scans']) + '.')
        if record['status'] == 'provisional':
            lines.append(f"- Missing evaluated checkpoint {meta['recorded_checkpoint']}. "
                         'Strict state compatibility and checkpoint hash verification are pending.')
        mismatches = [scenario for scenario, details in meta['scenario_signatures'].items()
                      if not details['matches_profiled_scenario']]
        if mismatches:
            lines.append(f"- Evaluation signatures differ for {', '.join(mismatches)}. "
                         'Consult the JSON for the configuration differences.')
        lines.append('')
    with output_file(path) as stream:
        stream.write('\n'.join(lines).rstrip() + '\n')
