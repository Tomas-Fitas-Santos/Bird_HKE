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
    from manuscript_complexity_ops import OperationAudit, scan_cost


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
