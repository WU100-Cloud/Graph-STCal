"""Targeted regression check: future observations cannot change past inputs."""

import unittest

import numpy as np

from preprocess import build_windows, causal_fill


class CausalPreprocessingTest(unittest.TestCase):
    def test_future_change_does_not_modify_past_window(self):
        raw = np.array([[0, 3], [2, 0], [0, 5], [0, 0], [8, 7]], dtype=np.float32)
        valid = raw > 0
        mean = np.array([4, 3], dtype=np.float32)
        filled = causal_fill(raw, valid, mean)
        changed = raw.copy()
        changed[4] = [80, 70]
        changed_filled = causal_fill(changed, changed > 0, mean)
        np.testing.assert_array_equal(filled[:4], changed_filled[:4])
        np.testing.assert_array_equal(filled[:, 0], [4, 2, 2, 2, 8])

        _, mask = build_windows(valid.astype(np.float32), np.array([2]), 2, 2)
        np.testing.assert_array_equal(mask[0, 0], [0, 0])
        np.testing.assert_array_equal(mask[0, 1], [1, 0])


if __name__ == "__main__":
    unittest.main()
