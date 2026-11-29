#!/usr/bin/env python3
"""Crée le CSV de séquences BIXI : n heures d'une station prédisent l'heure suivante."""

import argparse
import csv
import os
import tempfile
from collections import deque
from datetime import datetime, timedelta
from itertools import chain
from pathlib import Path


DATA_FILE = Path(__file__).parent / "datasets/bixi-stations-heures-mai-aout-2025.csv"
REQUIRED_COLUMNS = {
    "station", "arrondissement", "heure", "pluie", "soleil", "chaud",
    "travaux", "arrivees_cette_heure", "departs_cette_heure",
}
FEATURES = ("arrivees", "departs", "pluie", "soleil", "chaud", "travaux", "meteo_manquante")
# Variables de l'heure cible (colonnes du CSV horaire), écrites une fois par séquence, sans suffixe _t-.
CONTEXT_COLUMNS = (
    "heure_du_jour", "jour_semaine", "ferie",
    "temp_cible", "pluie_mm_cible", "nuages_cible", "vent_cible", "humidite_cible",
    "travaux_500m", "panne_metro_500m",
)
TARGET_WEATHER = ("temp_cible", "pluie_mm_cible", "nuages_cible", "vent_cible", "humidite_cible")
CONTEXT = (*CONTEXT_COLUMNS, "meteo_cible_manquante")
TARGETS = ("arrivees_suivante", "departs_suivante")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("La fenêtre doit être d'au moins 1 heure.")
    return number


def row_features(row: dict[str, str]) -> tuple[int, ...]:
    """Retourne les variables d'une heure ; une météo absente vaut 0 avec un indicateur."""
    if row["travaux"] not in ("true", "false"):
        raise ValueError(f"Valeur travaux invalide : {row['travaux']!r}.")
    weather = (row["pluie"], row["soleil"], row["chaud"])
    missing = "" in weather
    return (
        int(row["arrivees_cette_heure"]), int(row["departs_cette_heure"]),
        *(0 if missing else int(value) for value in weather),
        int(row["travaux"] == "true"), int(missing),
    )


def row_context(row: dict[str, str]) -> tuple[str, ...]:
    """Variables de l'heure cible ; une météo cible absente vaut 0 avec un indicateur."""
    missing = any(row[column] == "" for column in TARGET_WEATHER)
    return (
        *("0" if missing and column in TARGET_WEATHER else row[column] for column in CONTEXT_COLUMNS),
        str(int(missing)),
    )


def build_sequences(source: Path, output: Path, window: int) -> int:
    """Écrit une ligne par station et heure cible ayant `window` heures précédentes."""
    history: dict[tuple[str, str], deque] = {}
    last_hours: dict[tuple[str, str], datetime] = {}
    hour_text = hour = None
    written = 0
    temporary_path = None
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            missing = (REQUIRED_COLUMNS | set(CONTEXT_COLUMNS)) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Colonnes requises manquantes : {', '.join(sorted(missing))}. "
                    "Reconstruisez le CSV horaire avec build-station-hour-dataset.py."
                )
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=output.parent,
                prefix=f".{output.name}.", suffix=".tmp", delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                writer = csv.writer(temporary_file, lineterminator="\n")
                writer.writerow((
                    "sample_id", "station", "arrondissement", "heure_cible",
                    *(f"{name}_t-{lag}" for lag in range(window - 1, -1, -1) for name in FEATURES),
                    *CONTEXT, *TARGETS,
                ))
                for row in reader:
                    if row["heure"] != hour_text:
                        hour_text = row["heure"]
                        hour = datetime.fromisoformat(hour_text)
                    key = (row["station"], row["arrondissement"])
                    if key in last_hours and hour - last_hours[key] != timedelta(hours=1):
                        raise ValueError(f"Heures non consécutives pour {key[0]} à {hour_text}.")
                    last_hours[key] = hour

                    features = row_features(row)
                    past = history.setdefault(key, deque(maxlen=window))
                    if len(past) == window:
                        writer.writerow((
                            written, key[0], key[1], hour_text,
                            *chain.from_iterable(past), *row_context(row), features[0], features[1],
                        ))
                        written += 1
                    past.append(features)
        if written == 0:
            raise ValueError("Aucune séquence : fenêtre plus longue que l'historique.")
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crée le CSV de séquences : n heures pour prédire l'heure n+1."
    )
    parser.add_argument("--window", type=positive_int, default=24, help="Heures d'entrée (défaut : 24).")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="CSV station–heure source.")
    parser.add_argument("--output", type=Path, help="CSV de sortie (défaut : datasets/bixi-sequences-fenetre-Nh.csv).")
    args = parser.parse_args()
    output = args.output or DATA_FILE.with_name(f"bixi-sequences-fenetre-{args.window}h.csv")
    rows = build_sequences(args.input, output, args.window)
    print(f"{rows:,} séquences écrites dans {output}")


if __name__ == "__main__":
    main()
