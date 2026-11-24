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

    def test_rejects_x_y_sample_id_mismatch(self):
        y_path = self.split_dir / "y_train.csv"
        with y_path.open(newline="") as file:
            rows = list(csv.reader(file))
        rows[1][0] = "different"
        with y_path.open("w", newline="") as file:
            csv.writer(file).writerows(rows)

        with self.assertRaisesRegex(ValueError, "sample_id mismatch"):
            load_split(self.split_dir, "train")


if __name__ == "__main__":
    unittest.main()
