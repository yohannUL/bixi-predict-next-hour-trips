import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rnn_data import load_split


FEATURES = ("arrivees", "departs", "pluie", "soleil", "chaud", "travaux", "meteo_manquante")


class LoadSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.split_dir = Path(self.temp_dir.name)
        self.window = 2
        self.feature_columns = [
            f"{feature}_t-{lag}"
            for lag in (1, 0)
            for feature in FEATURES
        ]
        with (self.split_dir / "X_train.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", *self.feature_columns))
            writer.writerow(("10", *range(14)))
            writer.writerow(("11", *range(14, 28)))
        with (self.split_dir / "y_train.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", "arrivees_suivante", "departs_suivante"))
            writer.writerow(("10", 4, 5))
            writer.writerow(("11", 6, 7))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_ordered_disk_backed_arrays(self):
        data = load_split(self.split_dir, "train")

        self.assertEqual(data.X.shape, (2, 2, 7))
        self.assertEqual(data.y.shape, (2, 2))
        self.assertEqual(data.feature_names, FEATURES)
        self.assertEqual(data.window, 2)
        self.assertIsInstance(data.X, np.memmap)
        np.testing.assert_array_equal(data.X[0], np.arange(14, dtype=np.float32).reshape(2, 7))
        np.testing.assert_array_equal(data.y, [[4, 5], [6, 7]])

    def test_reuses_cache_when_csv_files_are_unchanged(self):
        first = load_split(self.split_dir, "train")
        second = load_split(self.split_dir, "train")

        self.assertEqual(first.X.filename, second.X.filename)
        self.assertEqual(first.y.filename, second.y.filename)

    def test_changed_csv_uses_new_cache_without_replacing_open_maps(self):
        original = load_split(self.split_dir, "train")
        y_path = self.split_dir / "y_train.csv"
        with y_path.open(newline="") as file:
            rows = list(csv.reader(file))
        rows[1][1] = "99"
        with y_path.open("w", newline="") as file:
            csv.writer(file).writerows(rows)

        updated = load_split(self.split_dir, "train")

        self.assertNotEqual(original.y.filename, updated.y.filename)
        np.testing.assert_array_equal(original.y[0], [4, 5])
        np.testing.assert_array_equal(updated.y[0], [99, 5])

    def test_rejects_x_y_sample_id_mismatch(self):
        y_path = self.split_dir / "y_train.csv"
        with y_path.open(newline="") as file:
            rows = list(csv.reader(file))
        rows[1][0] = "different"
        with y_path.open("w", newline="") as file:
            csv.writer(file).writerows(rows)

        with self.assertRaisesRegex(ValueError, "sample_id mismatch"):
            load_split(self.split_dir, "train")

    def test_splits_target_hour_columns_into_context(self):
        with (self.split_dir / "X_train.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", *self.feature_columns, "heure_du_jour", "temp_cible"))
            writer.writerow(("10", *range(14), 8, 21.5))
            writer.writerow(("11", *range(14, 28), 9, 22.0))

        data = load_split(self.split_dir, "train")

        self.assertEqual(data.X.shape, (2, 2, 7))
        self.assertEqual(data.context_names, ("heure_du_jour", "temp_cible"))
        np.testing.assert_array_equal(data.X[1], np.arange(14, 28, dtype=np.float32).reshape(2, 7))
        np.testing.assert_array_equal(data.C, [[8, 21.5], [9, 22.0]])

    def test_older_splits_have_empty_context(self):
        data = load_split(self.split_dir, "train")
        self.assertEqual(data.C.shape, (2, 0))
        self.assertEqual(data.context_names, ())

    def test_rejects_sequence_column_after_context(self):
        with (self.split_dir / "X_train.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", *self.feature_columns[:7], "heure_du_jour", *self.feature_columns[7:]))
            writer.writerow(("10", *range(7), 8, *range(7, 14)))
            writer.writerow(("11", *range(14, 21), 9, *range(21, 28)))

        with self.assertRaisesRegex(ValueError, "Sequence columns must come before"):
            load_split(self.split_dir, "train")

    def test_cached_split_keeps_context(self):
        first = load_split(self.split_dir, "train")
        second = load_split(self.split_dir, "train")

        self.assertEqual(first.C.filename, second.C.filename)
        self.assertEqual(second.C.shape, (2, 0))


if __name__ == "__main__":
    unittest.main()
