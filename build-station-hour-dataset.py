#!/usr/bin/env python3
"""Prépare les comptes de trajets BIXI par station et heure locale."""

import argparse
import csv
import io
import os
import re
import tempfile
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo


TRIPS_FILE = (
    Path(__file__).parent
    / "datasets/DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv"
)
OUTPUT_FILE = Path(__file__).parent / "datasets/bixi-stations-heures-mai-aout-2025.csv"
WEATHER_FILE = Path(__file__).parent / "datasets/meteo-montreal-2025-05-01_2025-08-31.csv"
WORKS_FILE = Path(__file__).parent / "datasets/entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv"
METRO_FILE = Path(__file__).parent / "datasets/Incidents métro_filtered_2025-05-01_2025-08-31.csv"
GTFS_FILE = Path(__file__).parent / "datasets/gtfs_stm.zip"
MONTREAL = ZoneInfo("America/Montreal")
# Jours fériés du Québec dans la période : Journée nationale des patriotes, Fête nationale, Fête du Canada.
HOLIDAYS = {date(2025, 5, 19), date(2025, 6, 24), date(2025, 7, 1)}
# Valeurs Meteostat de l'heure cible : colonne source -> colonne de sortie.
WEATHER_VALUES = {
    "temp": "temp_cible", "prcp": "pluie_mm_cible", "cldc": "nuages_cible",
    "wspd": "vent_cible", "rhum": "humidite_cible",
}
NEARBY_KM = 0.5
METRO_MIN_MINUTES = 10
METRO_LINE_NAMES = {"verte": 1, "orange": 2, "jaune": 4, "bleue": 5}
# Stations de correspondance : le GTFS les rattache à une seule ligne.
METRO_TRANSFERS = {"STATION_M132": {1, 2}, "STATION_M146": {1, 2, 4}, "STATION_M236": {2, 5}, "STATION_M272": {2, 5}}
PERIOD_START = datetime(2025, 5, 1, tzinfo=MONTREAL)
PERIOD_END = datetime(2025, 9, 1, tzinfo=MONTREAL)
EVENTS = (
    ("STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT", "STARTTIMEMS", "STARTSTATIONLATITUDE", "STARTSTATIONLONGITUDE"),
    ("ENDSTATIONNAME", "ENDSTATIONARRONDISSEMENT", "ENDTIMEMS", "ENDSTATIONLATITUDE", "ENDSTATIONLONGITUDE"),
)


def count_trips_by_hour(
    csv_path: Path,
    station_positions: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> dict[tuple[str, str, datetime], list[int]]:
    """Retourne (station, arrondissement, heure locale) -> [départs, arrivées]."""
    counts: dict[tuple[str, str, datetime], list[int]] = defaultdict(lambda: [0, 0])
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {column for event in EVENTS for column in event}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes BIXI manquantes : {', '.join(sorted(missing))}")

        for row in reader:
            for index, (name_column, borough_column, time_column, lat_column, lon_column) in enumerate(EVENTS):
                name = (row[name_column] or "").strip()
                borough = (row[borough_column] or "").strip()
                if not name or not borough:
                    continue
                try:
                    timestamp = int(row[time_column])
                    local_hour = datetime.fromtimestamp(
                        timestamp / 1000, tz=timezone.utc
                    ).astimezone(MONTREAL).replace(minute=0, second=0, microsecond=0)
                except (TypeError, ValueError, OverflowError, OSError):
                    continue
                if local_hour.year != 2025 or not 5 <= local_hour.month <= 8:
                    continue
                counts[(name, borough, local_hour)][index] += 1
                if station_positions is not None and (name, borough) not in station_positions:
                    try:
                        lat = float(row[lat_column])
                        lon = float(row[lon_column])
                        if -90 <= lat <= 90 and -180 <= lon <= 180:
                            station_positions[(name, borough)] = (lat, lon)
                    except (TypeError, ValueError):
                        pass

    return dict(counts)


def load_weather(path: Path) -> dict[datetime, tuple[str, str, str]]:
    """Indexe les indicateurs météo de Meteostat par heure UTC."""
    weather = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"year", "month", "day", "hour", "pluie", "soleil", "chaud"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes météo manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            hour = datetime(
                int(row["year"]), int(row["month"]), int(row["day"]),
                int(row["hour"]), tzinfo=timezone.utc,
            )
            weather[hour] = (row["pluie"], row["soleil"], row["chaud"])
    return weather


def load_works(path: Path) -> list[tuple[float, float, datetime, datetime, datetime]]:
    """Charge les travaux, leurs périodes et leur date de disponibilité."""
    works = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"latitude", "longitude", "duration_start_date", "duration_end_date", "load_date"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes travaux manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            if not all(row[column] for column in required):
                continue
            lat, lon = float(row["latitude"]), float(row["longitude"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            start = datetime.fromisoformat(row["duration_start_date"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(row["duration_end_date"].replace("Z", "+00:00"))
            loaded = datetime.fromisoformat(row["load_date"].replace("Z", "+00:00"))
            if any(value.tzinfo is None for value in (start, end, loaded)):
                raise ValueError("Dates des travaux sans fuseau horaire.")
            works.append((lat, lon, start.astimezone(timezone.utc), end.astimezone(timezone.utc), loaded.astimezone(timezone.utc)))
    return works


def load_weather_values(path: Path) -> dict[datetime, tuple[str, ...]]:
    """Indexe les valeurs Meteostat brutes (température, pluie, nuages, vent, humidité) par heure UTC.

    L'horodatage Meteostat correspond au début de l'heure cible : c'est l'alignement le plus
    corrélé aux départs BIXI (voir datasets/README.md).
    """
    values = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"year", "month", "day", "hour", *WEATHER_VALUES}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes météo manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            hour = datetime(
                int(row["year"]), int(row["month"]), int(row["day"]),
                int(row["hour"]), tzinfo=timezone.utc,
            )
            values[hour] = tuple(row[column] for column in WEATHER_VALUES)
    return values


def load_metro_stations(path: Path) -> list[tuple[float, float, frozenset[int]]]:
    """Lit les stations de métro (position et lignes) dans le GTFS de la STM."""
    with zipfile.ZipFile(path) as archive, archive.open("stops.txt") as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        stations = []
        for row in reader:
            if row.get("location_type") != "1" or not row["stop_id"].startswith("STATION_M"):
                continue
            lines = METRO_TRANSFERS.get(row["stop_id"], {int(row["stop_id"][9])})
            stations.append((float(row["stop_lat"]), float(row["stop_lon"]), frozenset(lines)))
    if not stations:
        raise ValueError(f"Aucune station de métro dans {path}.")
    return stations


def parse_metro_lines(text: str) -> set[int]:
    """« Ligne orange » -> {2}; « Ligne 1, 2 » -> {1, 2}."""
    lines = {number for name, number in METRO_LINE_NAMES.items() if name in text.lower()}
    return lines | {int(digit) for digit in re.findall(r"\b([1245])\b", text)}


def load_metro_outages(path: Path) -> list[tuple[datetime, datetime, frozenset[int]]]:
    """Charge les interruptions de service (incidents de type T) d'au moins METRO_MIN_MINUTES minutes."""
    outages = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Type d'incident", "Ligne", "Jour calendaire", "Heure de l'incident", "Heure de reprise"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes métro manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            if row["Type d'incident"] != "T":
                continue
            lines = parse_metro_lines(row["Ligne"])
            try:
                day = date.fromisoformat(row["Jour calendaire"])
                start = datetime.combine(day, datetime.strptime(row["Heure de l'incident"], "%H:%M").time(), MONTREAL)
                end = datetime.combine(day, datetime.strptime(row["Heure de reprise"], "%H:%M").time(), MONTREAL)
            except ValueError:
                continue
            if end < start:
                end += timedelta(days=1)
            if lines and end - start >= timedelta(minutes=METRO_MIN_MINUTES):
                outages.append((start.astimezone(timezone.utc), end.astimezone(timezone.utc), frozenset(lines)))
    return outages


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance à vol d'oiseau (formule de Haversine)."""
    lat_diff = radians(lat2 - lat1)
    lon_diff = radians(lon2 - lon1)
    a = sin(lat_diff / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(lon_diff / 2) ** 2
    return 2 * 6371 * asin(min(1, sqrt(a)))


def within_two_km(lat1: float, lon1: float, lat2: float, lon2: float) -> bool:
    """Mesure la distance à vol d'oiseau entre la station et un chantier."""
    return distance_km(lat1, lon1, lat2, lon2) <= 2


def write_hourly_csv(
    counts: dict[tuple[str, str, datetime], list[int]],
    output: Path,
    start: datetime = PERIOD_START,
    end: datetime = PERIOD_END,
    *,
    station_positions: dict[tuple[str, str], tuple[float, float]],
    weather: dict[datetime, tuple[str, str, str]],
    works: list[tuple[float, float, datetime, datetime, datetime]],
    weather_values: dict[datetime, tuple[str, ...]] | None = None,
    metro_stations: list[tuple[float, float, frozenset[int]]] = (),
    outages: list[tuple[datetime, datetime, frozenset[int]]] = (),
) -> int:
    """Écrit les heures, y compris celles sans trajet, pour chaque station observée."""
    weather_values = weather_values or {}
    no_weather = ("",) * len(WEATHER_VALUES)
    if not counts:
        raise ValueError("Aucune station avec des trajets dans la période.")
    stations = sorted(
        {(name, borough) for name, borough, _ in counts},
        # Le nom exact départage les stations qui ne diffèrent que par la casse (ordre stable d'une exécution à l'autre).
        key=lambda station: (station[1].casefold(), station[0].casefold(), station[1], station[0]),
    )
    missing_positions = set(stations) - set(station_positions)
    if missing_positions:
        raise ValueError(f"Coordonnées absentes pour {len(missing_positions)} station(s).")
    nearby_works = {
        station: [work for work in works if within_two_km(*station_positions[station], work[0], work[1])]
        for station in stations
    }
    close_works = {
        station: [work for work in nearby_works[station]
                  if distance_km(*station_positions[station], work[0], work[1]) <= NEARBY_KM]
        for station in stations
    }
    close_metro_lines = {
        station: frozenset().union(*(
            lines for lat, lon, lines in metro_stations
            if distance_km(*station_positions[station], lat, lon) <= NEARBY_KM
        ))
        for station in stations
    }
    start_utc = start.astimezone(timezone.utc)
    current_utc = start_utc
    end_utc = end.astimezone(timezone.utc)
    temporary_path = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.writer(temporary_file, lineterminator="\n")
            writer.writerow((
                "station", "arrondissement", "heure",
                "arrivees_heure_precedente", "departs_heure_precedente",
                "pluie", "soleil", "chaud", "travaux",
                "heure_du_jour", "jour_semaine", "ferie",
                *WEATHER_VALUES.values(), "travaux_500m", "panne_metro_500m",
                "arrivees_cette_heure", "departs_cette_heure",
            ))
            while current_utc < end_utc:
                hour = current_utc.astimezone(MONTREAL)
                next_utc = current_utc + timedelta(hours=1)
                previous_utc = current_utc - timedelta(hours=1)
                previous_hour = previous_utc.astimezone(MONTREAL)
                rain, sun, hot = weather.get(previous_utc, ("", "", ""))
                calendar = (hour.hour, hour.weekday(), int(hour.date() in HOLIDAYS))
                target_weather = weather_values.get(current_utc, no_weather)
                disrupted_lines = frozenset().union(*(
                    lines for outage_start, outage_end, lines in outages
                    if outage_start < next_utc and outage_end > current_utc
                ))
                for name, borough in stations:
                    station = (name, borough)
                    departures, arrivals = counts.get((name, borough, hour), (0, 0))
                    if current_utc == start_utc:
                        previous_arrivals = previous_departures = ""
                    else:
                        previous_departures, previous_arrivals = counts.get(
                            (name, borough, previous_hour), (0, 0)
                        )
                    work_nearby = any(
                        work_start < current_utc + timedelta(hours=1)
                        and work_end >= current_utc
                        and loaded <= current_utc
                        for _, _, work_start, work_end, loaded in nearby_works[station]
                    )
                    close_active_works = sum(
                        work_start < next_utc and work_end >= current_utc and loaded <= current_utc
                        for _, _, work_start, work_end, loaded in close_works[station]
                    )
                    metro_outage = int(bool(disrupted_lines & close_metro_lines[station]))
                    writer.writerow((
                        name, borough, hour.isoformat(), previous_arrivals,
                        previous_departures, rain, sun, hot, str(work_nearby).lower(),
                        *calendar, *target_weather, close_active_works, metro_outage,
                        arrivals, departures,
                    ))
                    written += 1
                current_utc += timedelta(hours=1)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crée le CSV BIXI horaire de mai à août 2025."
    )
    parser.parse_args()
    positions = {}
    counts = count_trips_by_hour(TRIPS_FILE, positions)
    rows = write_hourly_csv(
        counts, OUTPUT_FILE, station_positions=positions,
        weather=load_weather(WEATHER_FILE), works=load_works(WORKS_FILE),
        weather_values=load_weather_values(WEATHER_FILE),
        metro_stations=load_metro_stations(GTFS_FILE),
        outages=load_metro_outages(METRO_FILE),
    )
    print(f"{rows:,} lignes station–heure écrites dans {OUTPUT_FILE}")
    print("Première heure : comptes précédents inconnus (cellules vides).")


if __name__ == "__main__":
    main()
