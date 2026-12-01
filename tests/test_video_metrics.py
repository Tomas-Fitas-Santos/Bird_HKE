import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Bird_HKE'))
from tools.metrics import _evaluate_split, _temporal_metrics, compute_pck


class VideoMetricsTests(unittest.TestCase):
    def test_missing_prediction_only_fails_own_joint(self):
        gt = np.array([[10., 10.], [20., 20.], [30., 30.], [40., 40.]])
        pred = gt.copy()
        pred[0] = np.nan
        np.testing.assert_array_equal(
            compute_pck(pred, gt, np.ones(4), 100., apply_visibility=False),
            [0., 1., 1., 1.])

    def test_missing_ground_truth_and_coverage(self):
        joints = [[10., 10.], [20., 20.], [0., 0.], [40., 40.]]
        rows = [dict(joints=joints, joints_vis=[1, 0, 0, 1], bbox=[0, 0, 100, 100])
                for _ in range(3)]
        pred = np.repeat(np.array(joints, dtype=float)[None, ...], 3, axis=0)
        pred[:, 0] = np.nan
        pred[:, 2] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            with patch('tools.metrics.plot_pck_per_frame'), patch('tools.metrics.plot_pck_threshold_curve'):
                values = _evaluate_split(pred, rows, Path(directory), 25.)
        self.assertAlmostEqual(values['PCK@0.03_mean'], 2/3)
        self.assertAlmostEqual(values['PCK@0.05_visible_mean'], .5)
        self.assertAlmostEqual(values['PCK@0.05_occluded_mean'], 1.)
        self.assertEqual(values['gt_valid_keypoints'], 9)
        self.assertEqual(values['gt_matched_predictions'], 6)
        self.assertEqual(values['prediction_coverage'], .5)
        self.assertEqual(values['velocity_samples'], 2)
        self.assertEqual(values['acceleration_samples'], 1)

    def test_no_samples_not_perfect_score(self):
        pred = np.full((3, 4, 2), np.nan)
        metrics = _temporal_metrics(pred, np.ones_like(pred), .04, np.ones((3,4)))
        self.assertTrue(np.isnan(metrics['normalized_jitter']))
        self.assertTrue(np.isnan(metrics['velocity_error']))
        self.assertTrue(np.isnan(metrics['acceleration_error']))
        self.assertEqual(metrics['prediction_coverage'], 0.)

    def test_unavailable_gt_and_frame_mismatch(self):
        pred = np.ones((3,4,2))
        metrics = _temporal_metrics(pred, None, .04)
        self.assertTrue(np.isnan(metrics['velocity_error']))
        self.assertEqual(metrics['normalized_jitter'], 0.)
        with self.assertRaises(ValueError):
            _temporal_metrics(pred, np.ones((2,4,2)), .04)

if __name__ == '__main__':
    unittest.main()
