import unittest

import numpy as np

from rnn_metrics import count_metrics


class CountMetricsTests(unittest.TestCase):
    def test_calculates_per_target_and_joint_exact_accuracy(self):
        actual = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        predicted = np.array([[1.2, 2.4], [2.6, 5.2], [4.0, 6.0]], dtype=np.float32)

        metrics = count_metrics(actual, predicted)

        np.testing.assert_allclose(metrics["MAE"], [0.5333333, 0.5333333], rtol=1e-6)
        np.testing.assert_allclose(metrics["RMSE"], [np.sqrt(0.4), np.sqrt(8 / 15)], rtol=1e-6)
        np.testing.assert_allclose(metrics["Exact (%)"], [200 / 3, 200 / 3], rtol=1e-6)
        np.testing.assert_allclose(metrics["Within ±1 (%)"], [100, 200 / 3], rtol=1e-6)
        np.testing.assert_allclose(metrics["Rounded within ±1 (%)"], [100, 100], rtol=1e-6)
        self.assertAlmostEqual(metrics["Joint exact (%)"], 100 / 3)

    def test_reports_zero_and_nonzero_target_mae(self):
        actual = np.array([[0, 2], [1, 0], [0, 4]], dtype=np.float32)
        predicted = np.array([[1, 1], [2, 3], [2, 6]], dtype=np.float32)

        metrics = count_metrics(actual, predicted)

        np.testing.assert_allclose(metrics["Zero-target MAE"], [1.5, 3.0])
        np.testing.assert_allclose(metrics["Nonzero-target MAE"], [1.0, 1.5])

    def test_rejects_bad_shapes_and_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, r"same \(samples, targets\) shape"):
            count_metrics(np.zeros((2, 2)), np.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "two count targets"):
            count_metrics(np.zeros((2, 1)), np.zeros((2, 1)))
        with self.assertRaisesRegex(ValueError, "finite"):
            count_metrics(np.array([[1, np.nan]]), np.array([[1, 2]]))


if __name__ == "__main__":
    unittest.main()
