"""Known-shape checks for the manuscript operation handlers."""

import sys
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Bird_HKE/tools'))
    from manuscript_complexity_ops import OperationAudit, scan_cost, deformable_sampling_cost


@unittest.skipIf(torch is None, 'PyTorch is required')
class ManuscriptComplexityTests(unittest.TestCase):
    def measure(self, model, *inputs):
        model.eval()
        audit = OperationAudit()
        with torch.inference_mode(), audit.instrument(model), audit:
            output = model(*inputs)
        self.assertEqual(audit.unsupported, {})
        return output, audit

    def test_grouped_convolution_with_bias(self):
        conv = nn.Conv2d(4, 6, 3, groups=2)
        _, audit = self.measure(conv, torch.ones(1, 4, 5, 5))
        self.assertEqual(sum(r['macs'] for r in audit.rows.values()), 6 * 3 * 3 * 2 * 9)
        self.assertEqual(sum(r['scalar_flops'] for r in audit.rows.values()), 6 * 3 * 3)

    def test_transposed_grouped_convolution_with_bias(self):
        conv = nn.ConvTranspose2d(4, 6, 2, groups=2, stride=2)
        _, audit = self.measure(conv, torch.ones(1, 4, 3, 3))
        self.assertEqual(sum(r['macs'] for r in audit.rows.values()), 4 * 3 * 3 * 3 * 4)
        self.assertEqual(sum(r['scalar_flops'] for r in audit.rows.values()), 6 * 6 * 6)

    def test_linear_and_silu(self):
        net = nn.Sequential(nn.Linear(4, 3), nn.SiLU())
        _, audit = self.measure(net, torch.ones(2, 5, 4))
        self.assertEqual(sum(r['macs'] for r in audit.rows.values()), 120)
        self.assertEqual(sum(r['scalar_flops'] for r in audit.rows.values()), 30 + 5 * 30)

    def test_attention_query_key_value_geometry(self):
        audit = OperationAudit()
        q = torch.ones(2, 3, 4, 5)
        k = torch.ones(2, 3, 6, 5)
        v = torch.ones(2, 3, 6, 7)
        with torch.inference_mode(), audit:
            F.scaled_dot_product_attention(q, k, v)
        self.assertEqual(audit.unsupported, {})
        self.assertEqual(sum(r['macs'] for r in audit.rows.values()), 2 * 3 * 4 * 6 * (5 + 7))
        self.assertEqual(sum(r['scalar_flops'] for r in audit.rows.values()),
                         2 * 3 * 4 * (6 + 5 + 6 + 6 + 5 + 6))

    def test_scan_reference_arithmetic(self):
        shape = dict(batch=2, length=5, channels=3, states=4)
        # 120 state updates and 120 readout products, each one MAC.
        # 120 state elements each use dt*A, exp, dt*B and multiplication by u.
        self.assertEqual(scan_cost(**shape, skip=False, gate=False, bias=False, softplus=False),
                         (240, 480))
        # 30 skip MACs, 30 bias operations, 90 softplus operations, 180 gate operations.
        self.assertEqual(scan_cost(**shape, skip=True, gate=True, bias=True, softplus=True),
                         (270, 780))

    def test_dcnv4_nominal_sampling(self):
        # Four bilinear taps per sample, plus modulation and accumulation.
        self.assertEqual(deformable_sampling_cost(24, 9), (216, 1512))
        self.assertEqual(deformable_sampling_cost(24, 8), (192, 1344))
        with self.assertRaises(ValueError):
            deformable_sampling_cost(24, 0)
        audit = OperationAudit()
        x = torch.zeros(1, 2, 3, 4)
        offsets = torch.zeros(1, 2, 3, 32)
        args = (x, offsets, 3, 3, 1, 1, 1, 1, 1, 1,
                2, 2, 1.0, 1, False, 8, 32, False)
        result = audit.dcnv4_forward(lambda *a: x, *args)
        self.assertIs(result, x)
        self.assertEqual(audit.hrvmamba_kernels[0]["taps"], 9)
        self.assertEqual(sum(r["macs"] for r in audit.rows.values()), 216)
        self.assertEqual(sum(r["scalar_flops"] for r in audit.rows.values()), 1512)

    def test_oflex_same_recurrence_convention(self):
        audit = OperationAudit()
        u = torch.ones(2, 3, 5)
        a = torch.ones(3, 4)
        b = torch.ones(2, 1, 4, 5)
        d = torch.ones(3)
        output = audit.oflex_scan(lambda *args: u, u, u, a, b, b, d, d, True, 1, True)
        self.assertIs(output, u)
        self.assertEqual(audit.scans[0]["macs"], 270)
        self.assertEqual(audit.scans[0]["scalar_flops"], 600)
        self.assertEqual(audit.scans[0]["gate"], False)

    def test_mamba_cuda_scan_observation(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required')
        try:
            from mamba_ssm import Mamba
            from mamba_ssm.ops import selective_scan_interface
        except ImportError:
            self.skipTest('Mamba CUDA extensions are required')

        # Independently compare the fused output with an unfused forward using
        # the reference scan implementation, keeping all weights and inputs.
        torch.manual_seed(7)
        mamba = Mamba(8, d_state=3, d_conv=4, expand=2).cuda().eval()
        tensor = torch.randn(1, 5, 8, device='cuda')
        original, audit = self.measure(mamba, tensor)
        import mamba_ssm.modules.mamba_simple as mamba_simple
        from unittest.mock import patch
        try:
            mamba.use_fast_path = False
            with torch.inference_mode(), patch.object(
                    mamba_simple, 'selective_scan_fn', selective_scan_interface.selective_scan_ref):
                reference = mamba(tensor)
        finally:
            mamba.use_fast_path = True
        torch.testing.assert_close(original, reference, rtol=2e-4, atol=2e-5)
        scan, = audit.scans
        self.assertEqual((scan['batch'], scan['length'], scan['channels'], scan['states']),
                         (1, 5, 16, 3))
        self.assertEqual(scan['macs'], 560)
        self.assertEqual(scan['scalar_flops'], 1760)


if __name__ == '__main__':
    unittest.main()
