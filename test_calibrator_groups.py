"""Check that configured frequency groups match the bins they calibrate."""

import unittest

import numpy as np
import torch

from calibrator import FreqCalibrator


class FrequencyGroupsTest(unittest.TestCase):
    def make_calibrator(self, groups):
        return FreqCalibrator(1, 6, np.eye(1, dtype=np.float32), groups=groups)

    def test_two_groups_match_the_reported_dc_and_ac_split(self):
        model = self.make_calibrator(2)
        self.assertEqual(model.group_ids.tolist(), [0, 1, 1, 1])
        self.assertEqual(model.lambda_a.shape[-1], 2)

    def test_four_groups_use_all_four_frequency_bins(self):
        model = self.make_calibrator(4)
        self.assertEqual(model.group_ids.tolist(), [0, 1, 2, 3])
        signal = torch.tensor([[[1., 2., 3., 4., 5., 6.]]])
        model(signal).square().sum().backward()
        self.assertTrue(torch.all(model.lambda_a.grad != 0))

    def test_invalid_group_count_is_rejected(self):
        for groups in (0, 5):
            with self.assertRaises(ValueError):
                self.make_calibrator(groups)


if __name__ == "__main__":
    unittest.main()
