"""Check the drift boundary accounting used by the evaluation report."""

import unittest

import numpy as np

from eval import drift_window_masks


class DriftSegmentsTest(unittest.TestCase):
    def test_windows_are_disjoint_and_cover_each_prediction(self):
        origins = np.arange(8, 16)
        masks = drift_window_masks(origins, horizon=3, shift_start=12)
        self.assertEqual(origins[masks["pre_drift"]].tolist(), [8, 9])
        self.assertEqual(origins[masks["boundary"]].tolist(), [10, 11])
        self.assertEqual(origins[masks["drift_only"]].tolist(), [12, 13, 14, 15])
        self.assertTrue(np.array_equal(sum(masks.values()), np.ones(len(origins))))


if __name__ == "__main__":
    unittest.main()
