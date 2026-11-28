import tempfile
import unittest
import logging
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from rnn_data import SplitData

if torch is not None:
    from rnn_experiments import (
        comparison_rows,
        load_experiment_results,
        run_rnn_experiment,
        run_staged_search,
        configure_experiment_logging,
        save_experiment_result,
        select_window,
    )
    from rnn_baseline import RNNConfig


FEATURES = ("arrivees", "departs", "pluie", "soleil", "chaud", "travaux", "meteo_manquante")


def make_split(seed=1):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 5, size=(12, 3, len(FEATURES))).astype(np.float32)
    y = rng.integers(0, 5, size=(12, 2)).astype(np.float32)
    return SplitData(x, y, FEATURES, ("arrivees_suivante", "departs_suivante"), 3)


@unittest.skipIf(torch is None, "PyTorch is required for experiment tests")
class WindowSelectionTests(unittest.TestCase):
    def test_selects_newest_hours_and_rejects_too_large_window(self):
        data = make_split()
        selected = select_window(data, 2)

        self.assertEqual(selected.X.shape, (12, 2, 7))
        np.testing.assert_array_equal(selected.X, data.X[:, -2:, :])
        with self.assertRaisesRegex(ValueError, "between 1 and 3"):
            select_window(data, 4)


@unittest.skipIf(torch is None, "PyTorch is required for experiment tests")
class RNNExperimentTests(unittest.TestCase):
    def test_logs_stage_candidate_epoch_and_batch_progress(self):
        train, val = make_split(), make_split(seed=2)
        with tempfile.TemporaryDirectory() as temporary_dir:
            log_path = Path(temporary_dir) / "progress.log"
            logger = configure_experiment_logging(log_path, console=False, name="test.progress")
            _, results = run_staged_search(
                train,
                val,
                output_dir=temporary_dir,
                base_config=RNNConfig(hidden_size=4, batch_size=4, epochs=1),
                seed=10,
                device="cpu",
                windows=(1,),
                hidden_sizes=(4,),
                layer_counts=(1,),
                learning_rates=(1e-3,),
                logger=logger,
            )
            for handler in logger.handlers:
                handler.flush()
            content = log_path.read_text(encoding="utf-8")

            self.assertEqual(len(results), 2)
            self.assertIn("Stage 1/3 started", content)
            self.assertIn("Stage 2/3 started", content)
            self.assertIn("Stage 3/3 started", content)
            self.assertIn("train progress: batch 1/3", content)
            self.assertIn("validation progress: batch 1/3", content)
            self.assertIn("epoch 1/1 complete", content)
            self.assertIn("Search complete", content)

    def test_selects_checkpoint_by_mean_count_mae(self):
        train, val = make_split(), make_split(seed=2)
        _, result = run_rnn_experiment(
            train, val, window=2,
            config=RNNConfig(hidden_size=4, batch_size=4, epochs=1),
            seed=10, device="cpu",
        )

        self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(
            result["best_validation_mae"],
            float(np.mean(result["validation_metrics"]["MAE"])),
            places=6,
        )
        self.assertIn("Rounded within ±1 (%)", result["validation_metrics"])

    def test_staged_search_saves_ranked_results_and_checkpoints(self):
        train, val = make_split(), make_split(seed=2)
        with tempfile.TemporaryDirectory() as temporary_dir:
            _, results = run_staged_search(
                train,
                val,
                output_dir=temporary_dir,
                base_config=RNNConfig(hidden_size=4, batch_size=4, epochs=1),
                seed=10,
                device="cpu",
                windows=(1, 2),
                hidden_sizes=(4,),
                layer_counts=(1,),
                learning_rates=(1e-3,),
            )
            loaded = load_experiment_results(temporary_dir)
            rows = comparison_rows(loaded)

            self.assertEqual(len(results), 3)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(row["Model"] == "Repeat last hour" for row in rows), 2)
            self.assertEqual(results[0]["best_validation_mae"], min(r["best_validation_mae"] for r in results))
            self.assertTrue(all(Path(result["checkpoint"]).is_file() for result in results))
            self.assertNotIn("NaN", Path(results[0]["result_file"]).read_text())

    def test_result_identity_changes_when_source_data_changes(self):
        original_train, original_val = make_split(), make_split(seed=2)
        train = SplitData(
            original_train.X, original_train.y, original_train.feature_names,
            original_train.target_names, original_train.window, "train-a",
        )
        val = SplitData(
            original_val.X, original_val.y, original_val.feature_names,
            original_val.target_names, original_val.window, "validation",
        )
        _, result_a = run_rnn_experiment(
            train, val, window=2,
            config=RNNConfig(hidden_size=4, batch_size=4, epochs=1),
            seed=10, device="cpu",
        )
        with tempfile.TemporaryDirectory() as temporary_dir:
            path_a = Path(save_experiment_result(result_a, temporary_dir))
            train_b = SplitData(
                train.X, train.y, train.feature_names, train.target_names,
                train.window, "train-b",
            )
            _, result_b = run_rnn_experiment(
                train_b, val, window=2,
                config=RNNConfig(hidden_size=4, batch_size=4, epochs=1),
                seed=10, device="cpu",
            )
            path_b = Path(save_experiment_result(result_b, temporary_dir))
            self.assertNotEqual(path_a, path_b)

    def test_staged_search_rejects_same_split_for_train_and_validation(self):
        train = make_split()
        same_split = SplitData(
            train.X, train.y, train.feature_names, train.target_names,
            train.window, "same-data",
        )
        with tempfile.TemporaryDirectory() as temporary_dir:
            with self.assertRaisesRegex(ValueError, "different split data"):
                run_staged_search(
                    same_split,
                    same_split,
                    output_dir=temporary_dir,
                    windows=(1,),
                    hidden_sizes=(4,),
                    layer_counts=(1,),
                    learning_rates=(1e-3,),
                    device="cpu",
                )


if __name__ == "__main__":
    unittest.main()
