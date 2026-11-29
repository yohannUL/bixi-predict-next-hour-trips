#!/usr/bin/env python3
"""Filtre les données BIXI, travaux, métro et météo de mai à août 2025."""

import argparse
import csv
import gzip
import io
import os
import statistics
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import urlopen


PERIOD_START = datetime(2025, 5, 1, tzinfo=timezone.utc)
PERIOD_END = datetime(2025, 9, 1, tzinfo=timezone.utc)
PERIOD_END_INCLUSIVE = datetime(2025, 8, 31, 23, 59, 59, tzinfo=timezone.utc)
PERIOD_LABEL = "2025-05-01_2025-08-31"
OUTPUT_MARKER = "_filtered_"
WEATHER_URL = "https://data.meteostat.net/hourly/2025/71627.csv.gz"
METRO_SOURCE = "Incidents métro.xls"
METRO_DATE_COLUMN = "Jour calendaire"
WEATHER_FLAGS = ("pluie", "soleil", "chaud")
BIXI_COLUMNS = {
    "STARTTIMEMS", "STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT",
    "ENDSTATIONNAME", "ENDSTATIONARRONDISSEMENT",
}
WORK_COLUMNS = {"id", "duration_start_date", "duration_end_date"}
WEATHER_COLUMNS = {"year", "month", "day", "hour", "prcp", "cldc", "temp"}


@contextmanager
def atomic_output(path: Path):
    """Write to a temporary file and replace the output only after success."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            yield output
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def output_path(source: Path) -> Path:
    return source.with_name(f"{source.stem}{OUTPUT_MARKER}{PERIOD_LABEL}.csv")


def parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def filter_bixi(source: Path, destination: Path) -> int:
    """Keep trips with a start timestamp in the 2025 period (UTC)."""
    start_ms = int(PERIOD_START.timestamp() * 1000)
    end_ms = int(PERIOD_END.timestamp() * 1000)
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        missing = BIXI_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes BIXI manquantes : {', '.join(sorted(missing))}")
        with atomic_output(destination) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                try:
                    timestamp = int(row["STARTTIMEMS"])
                except (TypeError, ValueError):
                    continue
                if start_ms <= timestamp < end_ms:
                    writer.writerow(row)
                    count += 1
    return count


def filter_works(source: Path, destination: Path) -> tuple[set[str], int]:
    """Keep works active in the period and clip their start/end dates."""
    work_ids: set[str] = set()
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        missing = WORK_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes travaux manquantes : {', '.join(sorted(missing))}")
        with atomic_output(destination) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                try:
                    start = parse_datetime(row["duration_start_date"])
                    end = parse_datetime(row["duration_end_date"])
                except (TypeError, ValueError):
                    continue
                if start >= PERIOD_END or end < PERIOD_START:
                    continue
                if start < PERIOD_START:
                    row["duration_start_date"] = PERIOD_START.isoformat().replace("+00:00", "Z")
                if end >= PERIOD_END:
                    row["duration_end_date"] = PERIOD_END_INCLUSIVE.isoformat().replace("+00:00", "Z")
                writer.writerow(row)
                count += 1
                if row["id"]:
                    work_ids.add(row["id"])
    return work_ids, count


def filter_impacts(source: Path, destination: Path, work_ids: set[str]) -> int:
    """Keep impact records linked to a work active during the period."""
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if "id_request" not in (reader.fieldnames or []):
            raise ValueError(f"{source} ne contient pas la colonne id_request.")
        with atomic_output(destination) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row.get("id_request", "") in work_ids:
                    writer.writerow(row)
                    count += 1
    return count


def filter_metro(directory: Path) -> tuple[Path, int]:
    """Filter metro incidents by calendar date; preserve the original workbook."""
    source = directory / METRO_SOURCE
    if not source.is_file():
        raise ValueError(f"Fichier incidents métro introuvable : {source}")
    destination = directory / f"Incidents métro{OUTPUT_MARKER}{PERIOD_LABEL}.csv"
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.reader(input_file, delimiter=";")
        headers = next(reader, None)
        if headers and METRO_DATE_COLUMN not in headers:
            headers = next(reader, None)  # Older files start with a source description row.
        if not headers or METRO_DATE_COLUMN not in headers:
            raise ValueError(f"{source} ne contient pas la colonne {METRO_DATE_COLUMN}.")
        date_index = headers.index(METRO_DATE_COLUMN)
        with atomic_output(destination) as output_file:
            writer = csv.writer(output_file)
            writer.writerow(headers)
            for row in reader:
                if len(row) <= date_index:
                    continue
                try:
                    incident_date = date.fromisoformat(row[date_index])
                except ValueError:
                    continue
                if date(2025, 5, 1) <= incident_date <= date(2025, 8, 31):
                    writer.writerow(row)
                    count += 1
    return destination, count


def weather_flags(row: dict[str, str], hot_threshold: float) -> tuple[str, str, str]:
    precipitation, clouds, temperature = row["prcp"], row["cldc"], row["temp"]
    return (
        str(int(float(precipitation) > 0)) if precipitation else "",
        str(int(float(clouds) <= 2)) if clouds else "",
        str(int(float(temperature) >= hot_threshold)) if temperature else "",
    )


def filter_weather(destination: Path) -> tuple[int, float]:
    """Fetch hourly weather and flag hot hours at the period median temperature."""
    period_rows = []
    temperatures = []
    with urlopen(WEATHER_URL, timeout=30) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8-sig", newline="") as text:
                reader = csv.DictReader(text)
                missing = WEATHER_COLUMNS - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"Colonnes météo manquantes : {', '.join(sorted(missing))}")
                for row in reader:
                    try:
                        instant = datetime(
                            int(row["year"]), int(row["month"]),
                            int(row["day"]), int(row["hour"]), tzinfo=timezone.utc,
                        )
                    except (TypeError, ValueError):
                        continue
                    if not (PERIOD_START <= instant < PERIOD_END):
                        continue
                    period_rows.append(row)
                    if row["temp"]:
                        temperatures.append(float(row["temp"]))

    if not temperatures:
        raise ValueError("Aucune température disponible pour calculer la médiane de la période.")
    hot_threshold = statistics.median(temperatures)
    with atomic_output(destination) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=[*reader.fieldnames, *WEATHER_FLAGS])
        writer.writeheader()
        for row in period_rows:
            row.update(zip(WEATHER_FLAGS, weather_flags(row, hot_threshold)))
            writer.writerow(row)
    return len(period_rows), hot_threshold


def run(directory: Path, bixi_source: Path | None = None) -> tuple[list[tuple[Path, int]], float]:
    """Create every filtered CSV used by the 2025 hourly dataset."""
    bixi_source = bixi_source or next(
        (path for path in sorted(directory.glob("DonneesOuvertes*.csv")) if OUTPUT_MARKER not in path.stem),
        directory / f"DonneesOuvertes2025_010203040506070809101112{OUTPUT_MARKER}{PERIOD_LABEL}.csv",
    )
    if bixi_source is None:
        raise ValueError(f"Aucun CSV source BIXI trouvé dans {directory}")
    bixi_destination = directory / f"DonneesOuvertes2025_010203040506070809101112{OUTPUT_MARKER}{PERIOD_LABEL}.csv"
    works_source = directory / "entraves-travaux-en-cours.csv"
    impacts_source = directory / "impacts-entraves-travaux-en-cours.csv"

    bixi_count = filter_bixi(bixi_source, bixi_destination)
    works_destination = output_path(works_source)
    work_ids, works_count = filter_works(works_source, works_destination)
    impacts_destination = output_path(impacts_source)
    impacts_count = filter_impacts(impacts_source, impacts_destination, work_ids)
    metro_destination, metro_count = filter_metro(directory)
    weather_destination = directory / f"meteo-montreal-{PERIOD_LABEL}.csv"
    weather_count, hot_threshold = filter_weather(weather_destination)
    return [
        (bixi_destination, bixi_count),
        (works_destination, works_count),
        (impacts_destination, impacts_count),
        (metro_destination, metro_count),
        (weather_destination, weather_count),
    ], hot_threshold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filtre les CSV du modèle BIXI pour mai à août 2025."
    )
    parser.add_argument(
        "directory", nargs="?", type=Path,
        default=Path(__file__).parent / "datasets",
        help="Dossier des données (défaut : ./datasets)",
    )
    parser.add_argument(
        "--bixi-source", type=Path,
        help="CSV BIXI source; par défaut, le CSV de période existant.",
    )
    parser.add_argument(
        "--weather-only", action="store_true",
        help="Régénère uniquement le CSV météo, sans toucher aux autres fichiers.",
    )
    args = parser.parse_args()
    try:
        if args.weather_only:
            weather_path = args.directory / f"meteo-montreal-{PERIOD_LABEL}.csv"
            count, threshold = filter_weather(weather_path)
            results = [(weather_path, count)]
        else:
            results, threshold = run(args.directory, args.bixi_source)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path, count in results:
        print(f"{path}: {count:,} lignes conservées")
    print(f"Seuil chaud = médiane des températures disponibles : {threshold:.1f} °C; chaud=1 si temp >= seuil.")


if __name__ == "__main__":
    main()
