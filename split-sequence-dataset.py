#!/usr/bin/env python3
"""Sépare le CSV de séquences BIXI en X/y d'entraînement, de validation et de test."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path


DATA_DIR = Path(__file__).parent / "datasets"
DEFAULT_INPUT = DATA_DIR / "bixi-sequences-fenetre-24h.csv"
METADATA_COLUMNS = 4  # sample_id, station, arrondissement, heure_cible
TARGET_COLUMNS = 2
SPLITS = ("train", "val", "test")


def assign_hours(hours: list[str], percentages: dict[str, float], window: int) -> dict[str, str]:
    """Attribue chaque heure cible à un bloc chronologique et retire `window` heures par frontière."""
    total = len(hours)
    train_end = round(total * percentages["train"] / 100)
    val_end = round(total * (percentages["train"] + percentages["val"]) / 100)
    blocks = {"train": (0, train_end), "val": (train_end + window, val_end), "test": (val_end + window, total)}
    empty = [name for name, (start, end) in blocks.items() if start >= end]
    if empty:
        raise ValueError(
            f"Bloc vide après retrait de {window} h par frontière : {', '.join(empty)}. "
            "Réduisez la fenêtre ou ajustez les pourcentages."
        )
    return {hours[index]: name for name, (start, end) in blocks.items() for index in range(start, end)}


def split_dataset(
    source: Path, output_dir: Path, percentages: dict[str, float], pickle_path: Path | None = None,
) -> dict[str, int]:
    """Écrit X_*.csv et y_*.csv ; les échantillons restent dans l'ordre du fichier source."""
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.reader(input_file)
        header = next(reader, None)
        if not header or header[:METADATA_COLUMNS] != ["sample_id", "station", "arrondissement", "heure_cible"]:
            raise ValueError("En-tête de séquences invalide.")
        window = sum(column.startswith("arrivees_t-") for column in header)
        hours = []
        rows_per_hour: dict[str, int] = {}
        for row in reader:
            if not hours or row[3] != hours[-1]:
                hours.append(row[3])
            rows_per_hour[row[3]] = rows_per_hour.get(row[3], 0) + 1
    if len(set(hours)) != len(hours):
        raise ValueError("Les heures cibles ne sont pas regroupées dans le fichier.")

    hour_split = assign_hours(hours, percentages, window)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(SPLITS, 0)
    expected = dict.fromkeys(SPLITS, 0)
    for hour, name in hour_split.items():
        expected[name] += rows_per_hour[hour]
    feature_header = header[METADATA_COLUMNS:-TARGET_COLUMNS]
    # Colonnes de séquence (<variable>_t-<lag>) d'abord, puis variables de l'heure cible (sans suffixe).
    sequence_width = sum("_t-" in column for column in feature_header)
    feature_count = sequence_width // window
    context_header = feature_header[sequence_width:]
    if pickle_path is not None:
        import numpy as np

        arrays = {
            name: (
                np.empty((expected[name], window * feature_count + len(context_header)), dtype=np.float32),
                np.empty((expected[name], TARGET_COLUMNS), dtype=np.float32),
                np.empty(expected[name], dtype=np.int64),
            )
            for name in SPLITS
        }
    with ExitStack() as stack:
        input_file = stack.enter_context(source.open("r", encoding="utf-8-sig", newline=""))
        writers = {}
        for name in SPLITS:
            for prefix, columns in (("X", feature_header), ("y", header[-TARGET_COLUMNS:])):
                file = stack.enter_context(
                    (output_dir / f"{prefix}_{name}.csv").open("w", encoding="utf-8", newline="")
                )
                writers[prefix, name] = csv.writer(file, lineterminator="\n")
                writers[prefix, name].writerow(("sample_id", *columns))
        reader = csv.reader(input_file)
        next(reader)
        for row in reader:
            name = hour_split.get(row[3])
            if name is None:
                continue
            writers["X", name].writerow((row[0], *row[METADATA_COLUMNS:-TARGET_COLUMNS]))
            writers["y", name].writerow((row[0], *row[-TARGET_COLUMNS:]))
            if pickle_path is not None:
                x_array, y_array, id_array = arrays[name]
                x_array[counts[name]] = row[METADATA_COLUMNS:-TARGET_COLUMNS]
                y_array[counts[name]] = row[-TARGET_COLUMNS:]
                id_array[counts[name]] = int(row[0])
            counts[name] += 1
    if pickle_path is not None:
        import pickle

        data = {
            "feature_names": [column.rsplit("_t-", 1)[0] for column in feature_header[:feature_count]],
            "context_names": context_header,
            "target_names": header[-TARGET_COLUMNS:],
            "window": window,
        }
        for name, (x_array, y_array, id_array) in arrays.items():
            data[f"X_{name}"] = x_array[:, :sequence_width].reshape(len(x_array), window, feature_count)
            data[f"C_{name}"] = x_array[:, sequence_width:]
            data[f"y_{name}"] = y_array
            data[f"ids_{name}"] = id_array
        with pickle_path.open("wb") as pickle_file:
            pickle.dump(data, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sépare les séquences par heure cible, de la plus ancienne à la plus récente."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV de séquences source.")
    parser.add_argument("--output-dir", type=Path, help="Dossier de sortie (défaut : datasets/<nom du CSV>-split).")
    parser.add_argument("--train", type=float, default=70, help="Pourcentage d'entraînement (défaut : 70).")
    parser.add_argument("--val", type=float, default=15, help="Pourcentage de validation (défaut : 15).")
    parser.add_argument("--test", type=float, default=15, help="Pourcentage de test (défaut : 15).")
    parser.add_argument("--pickle", type=Path, help="Écrit aussi un .pkl de tableaux NumPy (X de forme échantillons × fenêtre × variables).")
    args = parser.parse_args()
    percentages = {"train": args.train, "val": args.val, "test": args.test}
    if any(value <= 0 for value in percentages.values()) or abs(sum(percentages.values()) - 100) > 1e-9:
        parser.error("Les pourcentages doivent être positifs et totaliser 100.")
    output_dir = args.output_dir or args.input.with_name(f"{args.input.stem}-split")
    counts = split_dataset(args.input, output_dir, percentages, args.pickle)
    for name, count in counts.items():
        print(f"{name}: {count:,} échantillons")
    print(f"Fichiers écrits dans {output_dir}")


if __name__ == "__main__":
    main()
