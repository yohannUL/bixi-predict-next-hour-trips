import tempfile
import unittest
from pathlib import Path

import numpy as np

from rnn_data import SplitData
from visualize_rnn_results import _metric_row, _plot_raw_within_one


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.metrics = {
            "MAE": [1.0, 2.0],
            "RMSE": [2.0, 3.0],
            "Exact (%)": [50.0, 40.0],
            "Within ±1 (%)": [70.0, 60.0],
            "Rounded within ±1 (%)": [80.0, 75.0],
            "Joint exact (%)": 30.0,
            "Zero-target MAE": [0.5, 0.6],
            "Nonzero-target MAE": [1.5, 2.5],
        }

    def test_metric_row_flattens_target_metrics_and_configuration(self):
        row = _metric_row(
            "candidate",
            "window",
            24,
            {
                "num_layers": 1,
                "hidden_size": 64,
                "dropout": 0.0,
                "learning_rate": 3e-4,
                "batch_size": 256,
                "epochs": 10,
            },
            "arrivees_suivante",
            self.metrics,
            0,
        )

        self.assertEqual(row["Window"], 24)
        self.assertEqual(row["MAE"], 1.0)
        self.assertEqual(row["Joint exact (%)"], 30.0)
        self.assertEqual(row["Hidden size"], 64)

    def test_raw_within_one_comparison_svg_is_written(self):
        evaluated = [
            {
                "model": "RNN-24h",
                "validation_mean_mae": 1.2,
                "test_metrics": {"Within ±1 (%)": [70, 68]},
            },
            {
                "model": "RNN-12h",
                "validation_mean_mae": 1.4,
                "test_metrics": {"Within ±1 (%)": [66, 65]},
            },
        ]
        persistence = {"Within ±1 (%)": [64, 63]}
        with tempfile.TemporaryDirectory() as temporary_dir:
            comparison_path = Path(temporary_dir) / "comparison.svg"
            _plot_raw_within_one(evaluated, persistence, comparison_path)

            self.assertGreater(comparison_path.stat().st_size, 0)
            self.assertIn(b"<svg", comparison_path.read_bytes()[:1000])

    def test_accuracy_and_mae_svg_helpers_write_svg(self):
        evaluated = [
            {
                "model": "RNN-24h",
                "validation_mean_mae": 1.2,
                "test_metrics": {
                    "MAE": [1.1, 1.3],
                    "Exact (%)": [50, 48],
                    "Within ±1 (%)": [70, 68],
                },
            }
        ]
        persistence = {"MAE": [1.8, 1.9], "Exact (%)": [42, 43], "Within ±1 (%)": [64, 63]}
        with tempfile.TemporaryDirectory() as temporary_dir:
            from visualize_rnn_results import _plot_accuracy_rates, _plot_test_mae

            mae_path = Path(temporary_dir) / "test-mae.svg"
            accuracy_path = Path(temporary_dir) / "test-accuracy.svg"
            _plot_test_mae(evaluated, persistence, mae_path)
            _plot_accuracy_rates(evaluated, persistence, accuracy_path)

            self.assertIn(b"<svg", mae_path.read_bytes()[:1000])
            self.assertIn(b"<svg", accuracy_path.read_bytes()[:1000])


if __name__ == "__main__":
    unittest.main()
