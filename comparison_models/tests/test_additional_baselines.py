"""Focused recipe and model contract tests for the FD-only baselines."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comparison_models.additional_baselines import BASELINES
from comparison_models.registry import COMPARISON_MODELS


class AdditionalBaselinesTests(unittest.TestCase):
    def test_fd_only_and_separate_storage(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.dict('os.environ', {'BIRD_HKE_TRAINED_MODELS_ROOT': root}):
                for model_id, spec in BASELINES.items():
                    self.assertEqual(COMPARISON_MODELS.models[model_id].scenarios, ('FD',))
                    self.assertEqual(spec.run_dir(),
                                     Path(root).resolve() / 'External_Baselines' /
                                     spec.name / 'FD' / 'seed_2026')

    @unittest.skipUnless((BASELINES['rtmpose-l'].checkout /
                          BASELINES['rtmpose-l'].source_config).is_file(),
                         'pinned RTMPose source required')
    def test_rtmpose_l_dimensions_and_stage_regularization(self):
        from comparison_models.rtmpose_l.model import model_config, training_pipeline

        cfg = model_config()
        self.assertEqual((cfg['backbone']['deepen_factor'], cfg['backbone']['widen_factor']), (1., 1.))
        head = cfg['head']
        self.assertEqual((head['in_channels'], head['out_channels']), (1024, 4))
        self.assertEqual(head['in_featuremap_size'], (8, 8))
        self.assertEqual(head['input_size'], (256, 256))
        self.assertEqual(head['gau_cfg']['s'], 128)
        self.assertIsNone(cfg['backbone']['init_cfg'])
        base = [{'type': 'BirdGazeTopdownAffine'}, {'type': 'GenerateTarget'}]
        for final, p in ((False, 1.), (True, .5)):
            stage = training_pipeline(base, head['decoder'], final_stage=final)
            self.assertEqual(stage[0], base[0])
            self.assertEqual(stage[1]['type'], 'YOLOXHSVRandomAug')
            self.assertEqual(stage[2]['transforms'][-1]['p'], p)
            self.assertEqual(stage[-1]['encoder'], head['decoder'])

    @unittest.skipUnless((BASELINES['hrvmamba-base'].checkout /
                          BASELINES['hrvmamba-base'].source_config).is_file(),
                         'pinned HRVMamba source required')
    def test_hrvmamba_dimensions_and_official_scan(self):
        from comparison_models.hrvmamba.model import model_config

        model = model_config()
        extra = model['backbone']['extra']
        self.assertEqual(extra['stage4']['num_channels'], (80, 160, 320, 640))
        for index, count in ((2, 1), (3, 4), (4, 2)):
            stage = extra[f'stage{index}']
            self.assertEqual(stage['num_modules'], count)
            self.assertEqual(stage['num_blocks'], (2,) * index)
            self.assertEqual(stage['forward_type'], 'v05_noz')
            self.assertEqual(stage['ssm_d_state'], 1)
        self.assertNotIn('init_cfg', model['backbone'])
        self.assertEqual(model['head']['out_channels'], 4)

    @unittest.skipUnless((BASELINES['hrformer-b'].checkout /
                          BASELINES['hrformer-b'].source_config).is_file(),
                         'pinned HRFormer source required')
    def test_hrformer_widths_heads_and_windows(self):
        from comparison_models.hrformer.model import model_config

        model = model_config()
        extra = model['backbone']['extra']
        channels = (78, 156, 312, 624)
        for index, count in ((2, 1), (3, 4), (4, 2)):
            stage = extra[f'stage{index}']
            self.assertEqual(stage['num_channels'], channels[:index])
            self.assertEqual(stage['num_heads'], [2, 4, 8, 16][:index])
            self.assertEqual(stage['num_window_sizes'], [7] * index)
            self.assertEqual(stage['num_modules'], count)
            self.assertEqual(stage['num_blocks'], (2,) * index)
        self.assertEqual(model['head']['out_channels'], 4)
        self.assertEqual(model['head']['final_layer']['kernel_size'], 1)
        self.assertTrue(model['test_cfg']['shift_heatmap'])
