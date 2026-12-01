"""CPU contract tests for the inference-only external video adapters."""
import unittest
import numpy as np
import torch

from Bird_HKE.tools.external_video_inference import (
    prepare_crop, predict_external_pose, validation_heatmaps,
)


class FixedHeatmaps(torch.nn.Module):
    def __init__(self, posebh=False):
        super().__init__()
        self.posebh = posebh

    def forward(self, image):
        result = image.new_zeros((image.shape[0], 4, 64, 64))
        result[:, :, 32, 32] = 1.
        return (result, image.new_zeros((image.shape[0], 64, 64, 64))) if self.posebh else result


class ExternalVideoInferenceTests(unittest.TestCase):
    def test_crop_and_inverse_affine_for_both_models(self):
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        box = [(60, 30), (220, 150)]
        tensor, center, scale, offset = prepare_crop(image, box)
        self.assertEqual(tuple(tensor.shape), (1, 3, 256, 256))
        np.testing.assert_allclose(center + offset, [140, 90])
        self.assertAlmostEqual(float(scale), 1.0)
        for name in ("vitpose-b", "posebh-b"):
            pose, score = predict_external_pose(name, FixedHeatmaps(name == "posebh-b"),
                                                image, box, torch.device("cpu"))
            np.testing.assert_allclose(pose[0], [[140,90]]*4, atol=1e-5)
            np.testing.assert_allclose(score, 1.)

    def test_posebh_regression_not_embedding(self):
        regression = torch.zeros(1, 4, 64, 64)
        embedding = torch.ones(1, 64, 64, 64)
        self.assertIs(validation_heatmaps("posebh-b", (regression, embedding)), regression)

    def test_invalid_detection(self):
        with self.assertRaises(ValueError):
            prepare_crop(np.zeros((16,16,3), dtype=np.uint8), [(5,5),(5,8)])


if __name__ == "__main__":
    unittest.main()
