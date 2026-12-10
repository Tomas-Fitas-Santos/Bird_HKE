"""Operation accounting for the manuscript profiler, independent of trainer logs."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from math import prod
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


DATA_MOVEMENT = set('''alias as_strided as_strided_ cat chunk clone contiguous copy_
detach detach_ empty empty_like empty_strided expand expand_as flip index
index_select lift_fresh lift_fresh_copy narrow new_empty new_zeros permute
reshape resize_ select select_backward slice slice_backward split split_with_sizes
squeeze stack t to transpose unbind unfold unsqueeze view _unsafe_view view_as
_reshape_alias _to_copy constant_pad_nd reflection_pad2d replication_pad2d
upsample_nearest1d upsample_nearest2d upsample_nearest3d _upsample_nearest_exact2d
zeros zeros_like ones ones_like full full_like fill_ zero_ repeat _local_scalar_dense
arange scalar_tensor index_put_ gather masked_fill masked_fill_ where rand uniform_
flatten reshape_as embedding pad is_same_size _assert_async record_stream set_ _efficientzerotensor'''.split())
POINTWISE = {
    **dict.fromkeys('add sub mul div rsub true_divide floor_divide remainder neg abs '
                    'square sqrt rsqrt reciprocal exp exp2 log log1p erf sin cos '
                    'tanh pow clamp_min clamp_max maximum minimum relu threshold '
                    'relu6 eq ne lt le gt ge isinf isnan ceil floor round'.split(), 1),
    'clamp': 2, 'sigmoid': 4, 'silu': 5, 'gelu': 5, 'softplus': 3,
    'addcmul': 2, 'addcdiv': 2, 'lerp': 3, 'hardsigmoid': 4, 'hardswish': 5,
}
PROFILER_DOT_OPS = {'aten::addmm', 'aten::mm', 'aten::bmm', 'aten::matmul'}


def softmax_flops(elements, rows):
    # Stable softmax: max, subtract, exp, sum, divide.
    return 5 * elements - 2 * rows


def scan_cost(batch, length, channels, states, *, skip, gate, bias, softplus):
    """Dense real-valued selective recurrence and readout, with zero initial state."""
    tokens = batch * length * channels
    # Each state updates via one MAC and contributes one MAC to the readout.
    # dt*A, dt*B, and multiplication by u, plus one exp, are separate.
    macs = tokens * (2 * states + skip)
    scalar = tokens * (4 * states + bias + 3 * softplus + 6 * gate)
    return macs, scalar


def tensor_list(tree):
    return [value for value in tree_leaves(tree) if isinstance(value, torch.Tensor)]


class OperationAudit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.module_stack = []
        self.visits = Counter()
        self.rows = defaultdict(Counter)
        self.unsupported = Counter()
        self.raw_comparable_flops = Counter()
        self.scans = []
        self.expected_scans = []

    @property
    def module(self):
        return self.module_stack[-1] if self.module_stack else '<forward>'

    def record(self, operation, macs=0, scalar=0, *, disposition='counted'):
        row = self.rows[self.module, operation, disposition]
        row.update(calls=1, macs=macs, scalar_flops=scalar)

    def selective_scan(self, original, u, delta, a, b, c, d, z, bias, softplus):
        batch, channels, length = u.shape
        if a.is_complex() or a.shape[0] != channels or b.ndim != 4 or c.ndim != 4:
            raise RuntimeError('Unsupported selective scan state or B/C layout')
        states = a.shape[1]
        flags = dict(skip=d is not None, gate=z is not None,
                     bias=bias is not None, softplus=bool(softplus))
        macs, scalar = scan_cost(batch, length, channels, states, **flags)
        self.record('selective_scan_cuda.fwd', macs, scalar)
        self.scans.append(dict(module=self.module, batch=batch, length=length,
                               channels=channels, states=states, b_shape=list(b.shape),
                               c_shape=list(c.shape), macs=macs, scalar_flops=scalar, **flags))
        return original(u, delta, a, b, c, d, z, bias, softplus)

    def observe_modules(self, model, stack):
        for path, module in model.named_modules():
            name = path or '<model>'

            def enter(layer, inputs, name=name):
                self.module_stack.append(name)
                self.visits[name] += 1
                if layer.__class__.__name__ in {'Mamba', 'MambaVisionMixer'}:
                    batch, length, _ = inputs[0].shape
                    channels, states = layer.A_log.shape
                    self.expected_scans.append((name, batch, length, channels, states))

            def leave(layer, inputs, output):
                self.module_stack.pop()

            stack.callback(module.register_forward_pre_hook(enter).remove)
            stack.callback(module.register_forward_hook(leave, always_call=True).remove)

    @contextmanager
    def instrument(self, model):
        with ExitStack() as stack:
            self.observe_modules(model, stack)
            if any(layer.__class__.__name__ in {'Mamba', 'MambaVisionMixer'}
                   for layer in model.modules()):
                import selective_scan_cuda

                original = selective_scan_cuda.fwd
                stack.enter_context(patch.object(
                    selective_scan_cuda, 'fwd', lambda *args: self.selective_scan(original, *args)))
            yield

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        schema = func._schema.name
        name = schema.split('::')[-1]
        outputs = tensor_list(result)
        inputs = tensor_list((args, kwargs))
        if name in DATA_MOVEMENT and schema.startswith('aten::'):
            self.record(schema, disposition='data movement or setup')
            return result
        if name == 'dropout' and not args[2]:
            self.record(schema, disposition='identity in eval mode')
            return result
        if not any(t.is_floating_point() or t.is_complex() for t in inputs + outputs):
            self.record(schema, disposition='non-floating-point')
            return result
        counts = self.count(name, args, kwargs, outputs)
        if counts is None:
            self.unsupported[schema] += 1
            self.record(schema, disposition='unsupported')
        else:
            self.record(schema, *counts)
        return result

    def count(self, name, args, kwargs, outputs):
        n = outputs[0].numel() if outputs else 0
        operation = name.rstrip('_')
        if operation in POINTWISE:
            scalar = POINTWISE[operation]
            if operation in {'add', 'sub'} and kwargs.get('alpha', 1) != 1:
                scalar += 1
            return 0, scalar * n
        if name in {'conv1d', 'conv2d', 'conv3d', 'conv_transpose1d',
                    'conv_transpose2d', 'conv_transpose3d', 'convolution', '_convolution'}:
            x, weight = args[:2]
            bias = args[2] if len(args) > 2 else kwargs.get('bias')
            transposed = ('transpose' in name or
                          (name in {'convolution', '_convolution'} and args[6]))
            if transposed:
                return x.numel() * prod(weight.shape[1:]), n if bias is not None else 0
            macs = n * prod(weight.shape[1:])
            if weight.ndim == 4:
                self.raw_comparable_flops['conv2d'] += 2 * macs
            return macs, n if bias is not None else 0
        if name == 'linear':
            macs = n * args[1].shape[-1]
            self.raw_comparable_flops['gemm'] += 2 * macs
            bias = args[2] if len(args) > 2 else kwargs.get('bias')
            return macs, n if bias is not None else 0
        if name == 'einsum':
            if args[0].replace(' ', '') != 'bkn,bcn->bkc':
                return None
            macs = n * args[1][0].shape[-1]
            self.raw_comparable_flops['gemm'] += 2 * macs
            return macs, 0
        if name in {'addmm', 'mm', 'bmm', 'matmul', 'mv', 'dot', 'addmv', 'baddbmm'}:
            additive = name in {'addmm', 'addmv', 'baddbmm'}
            x = args[1] if additive else args[0]
            macs = n * x.shape[-1]
            scalar = 0
            if additive:
                beta, alpha = kwargs.get('beta', 1), kwargs.get('alpha', 1)
                scalar = n * ((beta != 0) + (beta not in (0, 1)) + (alpha != 1))
            if f'aten::{name}' in PROFILER_DOT_OPS:
                self.raw_comparable_flops['gemm'] += 2 * macs
            return macs, scalar
        if name in {'softmax', '_softmax', '_safe_softmax', '_log_softmax', 'log_softmax'}:
            rows = n // args[0].shape[args[1]]
            return 0, softmax_flops(n, rows) + (rows if 'log' in name else 0)
        if name.startswith(('_scaled_dot_product', 'scaled_dot_product')):
            q, k, v = args[:3]
            scores = prod(q.shape[:-1]) * k.shape[-2]
            if 'flash' not in name and len(args) > 3 and isinstance(args[3], torch.Tensor):
                raise RuntimeError(f'Masked fused attention requires a separate formula: {name}')
            if name == 'scaled_dot_product_attention':
                if (kwargs.get('is_causal', len(args) > 5 and args[5])
                        or kwargs.get('dropout_p', args[4] if len(args) > 4 else 0)
                        or kwargs.get('attn_mask') is not None
                        or kwargs.get('enable_gqa', False)):
                    return None
            # Dense non-causal, unmasked attention used by the final models.
            macs = scores * (q.shape[-1] + v.shape[-1])
            self.raw_comparable_flops['sdpa'] += 2 * macs
            return macs, scores + softmax_flops(scores, prod(q.shape[:-1]))
        if name in {'batch_norm', 'native_batch_norm', '_native_batch_norm_legit_no_training',
                    '_native_batch_norm_legit', 'cudnn_batch_norm', 'miopen_batch_norm'}:
            no_training_arg = name == '_native_batch_norm_legit_no_training'
            if not no_training_arg and args[5]:
                raise RuntimeError('Profiler observed training-mode batch normalization')
            affine = (args[1] is not None) + (args[2] is not None)
            return 0, (2 + affine) * n + 2 * args[0].shape[1]
        if name in {'layer_norm', 'native_layer_norm'}:
            rows = n // prod(args[1])
            affine = sum(index < len(args) and args[index] is not None for index in (2, 3))
            return 0, (5 + affine) * n + 2 * rows
        if name == 'linalg_vector_norm':
            if len(args) > 1 and args[1] != 2:
                return None
            return 0, 2 * args[0].numel()
        if name in {'sum', 'mean', 'amax', 'amin', 'max', 'min', 'argmax', 'argmin', 'prod'}:
            return 0, args[0].numel() - n + (n if name == 'mean' else 0)
        if name in {'sort', 'topk'}:
            # See the report for the comparison estimate and its limits.
            dim = args[1] if name == 'sort' and len(args) > 1 else (
                args[2] if name == 'topk' and len(args) > 2 else -1)
            width = args[0].shape[dim]
            return 0, args[0].numel() * (width - 1).bit_length()
        if name == 'cumsum':
            return 0, n - n // args[0].shape[args[1]]
        if name.startswith(('avg_pool', 'adaptive_avg_pool', '_adaptive_avg_pool')):
            if 'adaptive' in name:
                axes = [sum(((i + 1) * src + dst - 1) // dst - i * src // dst
                            for i in range(dst))
                        for src, dst in zip(args[0].shape[2:], outputs[0].shape[2:])]
                return 0, prod(args[0].shape[:2]) * prod(axes)
            kernel = args[1]
            return 0, n * (prod(kernel) if isinstance(kernel, (list, tuple)) else kernel)
        if name.startswith('max_pool'):
            return 0, n * (prod(args[1]) - 1)
        if name in {'upsample_bilinear2d', '_upsample_bilinear2d_aa'}:
            if name.endswith('_aa'):
                return None
            return 0, 7 * n
        if name == 'upsample_bicubic2d':
            return 0, 35 * n
        if name == '_causal_conv1d_fwd_cpp':
            x, weight, bias, _, _, _, _, silu = args
            return x.numel() * weight.shape[-1], x.numel() * ((bias is not None) + 5 * silu)
        return None
