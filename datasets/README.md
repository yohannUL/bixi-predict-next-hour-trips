# BIXI dataset: May–August 2025

This folder contains source data and filtered data for the hourly BIXI model.
The period is May 1 through August 31, 2025, inclusive. BIXI timestamps are
Unix milliseconds. The hourly output uses the `America/Montreal` time zone.

## Source data

| File | Use |
| --- | --- |
| `DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv` | BIXI trip records for the period. |
| `entraves-travaux-en-cours.csv` | Municipal work records, dates, and coordinates. |
| `impacts-entraves-travaux-en-cours.csv` | Work impacts linked by work ID. |
| `Incidents métro.xls` | Metro incident records (STM, `https://donneesouvertes.stm.info/fichiers/Incidents%20m%C3%A9tro.csv`, a `;`-separated CSV). Used for `panne_metro_500m`. Older copies start with a description row; `filter-data.py` accepts both formats. |
| `gtfs_stm.zip` | STM GTFS feed (`https://www.stm.info/sites/default/files/gtfs/gtfs_stm.zip`). Only `stops.txt` is read, for metro station positions and lines. |
| Meteostat hourly endpoint | `https://data.meteostat.net/hourly/2025/71627.csv.gz`; station `71627` is Montréal–Trudeau Airport. |

## Filter data

Run from the repository root:

```sh
python3 filter-data.py
```

Use `--weather-only` to refresh only the Meteostat CSV and its median-based
`chaud` flag. This mode does not change the other filtered files.

Use `--bixi-source PATH` to select a raw BIXI CSV. Without it, the script uses
an unfiltered `DonneesOuvertes*.csv` if one is present. Otherwise, it uses the
existing period-filtered file. Filtering that period file cannot restore trips
that are not in the file.

The script writes these outputs:

| Output | Rule |
| --- | --- |
| `DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv` | Keep trips whose start time is within the period. |
| `entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv` | Keep works active in any part of the period. Clip start and end dates to the period. |
| `impacts-entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv` | Keep impacts whose `id_request` matches an included work `id`. |
| `Incidents métro_filtered_2025-05-01_2025-08-31.csv` | Keep incidents with a calendar date in the period. Preserve all incident types. |
| `meteo-montreal-2025-05-01_2025-08-31.csv` | Fetch Meteostat hourly data and keep hours in the period. |

Weather flags:

- `pluie=1` when `prcp > 0 mm`; otherwise `0`.
- `soleil=1` when cloud cover `cldc <= 2` on Meteostat's 0–8 scale. This means low cloud cover, not measured sunshine or daylight.
- Calculate the median of all available hourly `temp` values in May–August 2025.
- `chaud=1` when `temp >= median`; otherwise `0`. The current threshold is 20.2 °C.
- Missing weather measurements produce empty flags, not zero.

Each output is written to a temporary file first. A completed output replaces
the previous output. The source files stay unchanged.

## Build hourly BIXI data

Run after filtering:

```sh
python3 build-station-hour-dataset.py
```

This creates `bixi-stations-heures-mai-aout-2025.csv`. It has one row for every
observed station and every local hour in the period, including hours with no
trips.

| Column | Meaning |
| --- | --- |
| `station`, `arrondissement` | Station name and borough. |
| `heure` | Start of the local hour, with UTC offset. |
| `arrivees_heure_precedente`, `departs_heure_precedente` | Trip counts from the previous local hour. Empty for the first hour. |
| `pluie`, `soleil`, `chaud` | Weather flags from the previous UTC hour. |
| `travaux` | `true` if a work site is within 2 km, active during this hour, and has `load_date` no later than the hour start. Distance uses the Haversine great-circle formula. |
| `heure_du_jour` | Local hour of the row, 0–23. |
| `jour_semaine` | Local weekday, 0 = Monday to 6 = Sunday. |
| `ferie` | `1` on a Québec public holiday in the period: May 19, June 24, July 1. |
| `temp_cible`, `pluie_mm_cible`, `nuages_cible`, `vent_cible`, `humidite_cible` | Meteostat values for this hour: temperature (°C), precipitation (mm), cloud cover (0–8), wind speed (km/h), relative humidity (%). Empty when missing (the last three hours of August 31). |
| `travaux_500m` | Number of work sites within 500 m, active during this hour, with `load_date` no later than the hour start. |
| `panne_metro_500m` | `1` if a metro service interruption overlaps this hour on a line that has a station within 500 m. An interruption is an incident of type `T` that lasts at least 10 minutes (`Heure de reprise` − `Heure de l'incident`), on any cause. |
| `arrivees_cette_heure`, `departs_cette_heure` | Targets: trip counts in the current hour. |

The columns from `heure_du_jour` to `panne_metro_500m` describe the hour to
predict, not the past. Calendar values are always known in advance. The weather,
work and metro values are the observed ones: a model that uses them assumes a
perfect forecast, so it measures the largest possible gain from these sources.
The previous-hour flags `pluie`, `soleil` and `chaud` remain for the realistic,
lagged version.

Notes on the target-hour weather:

- The Meteostat timestamp is matched to the start of the hour to predict. Among
  shifts of −2 to +2 hours, this one has the strongest correlation with hourly
  departures (r = −0.43 between departures, relative to the same hour and day
  type, and `log1p(prcp)`).
- Meteostat takes `prcp` for this station from the DWD MOSMIX model, not from a
  rain gauge: the ECCC airport station publishes no hourly precipitation.
  Temperature, wind and humidity come from ECCC observations.

Stations are sorted by borough and name, ignoring case, with the exact name as
a tie-breaker. Two runs on the same inputs produce the same file.

## Build sequence data for RNN and LSTM models

Install the Python dependencies from the repository root:

```sh
python3 -m pip install -r requirements.txt
```

Run after building the hourly data:

```sh
python3 build-sequence-dataset.py --window 24
```

`--window n` sets the number of input hours. The default is 24. The command
creates `bixi-sequences-fenetre-24h.csv` (the name uses the window value). Each row
contains `n` consecutive hours from one station and the arrivals and departures
of the next hour. The original hourly CSV does not change. The script stops if a
station has a gap in its hours.

| Column | Meaning |
| --- | --- |
| `sample_id` | Row number, used to match X and y rows. |
| `station`, `arrondissement`, `heure_cible` | Station and the hour to predict. |
| `<feature>_t-<lag>` | Input features, oldest hour first. `t-0` is the hour just before the target. |
| `arrivees_suivante`, `departs_suivante` | Targets: counts in the target hour. |

Features per hour: `arrivees`, `departs`, `pluie`, `soleil`, `chaud`,
`travaux`, and `meteo_manquante`. Missing weather becomes 0 and sets
`meteo_manquante` to 1. The previous-hour count columns are not repeated.
With `--window 24`, the file has 3,422,832 rows.

After the `_t-` columns, each row has the target-hour columns, without a
suffix: `heure_du_jour`, `jour_semaine`, `ferie`, `temp_cible`,
`pluie_mm_cible`, `nuages_cible`, `vent_cible`, `humidite_cible`,
`travaux_500m`, `panne_metro_500m`, and `meteo_cible_manquante`. Missing
target-hour weather becomes 0 and sets `meteo_cible_manquante` to 1. The
script stops if the hourly CSV lacks these columns; rebuild it first.

## Split sequence data

```sh
python3 split-sequence-dataset.py --train 70 --val 15 --test 15
```

The split is chronological by target hour, from oldest to newest. All stations
with the same target hour go to the same split. The script drops `n` target
hours at each boundary, so no input window overlaps another split. The
percentages must be positive and total 100. The default is 70/15/15.

The script writes `X_train.csv`, `y_train.csv`, `X_val.csv`, `y_val.csv`,
`X_test.csv`, and `y_test.csv` to `<sequence file name>-split/`. Matching X and
y rows share the same `sample_id`. With `--window 24` and 70/15/15, the splits
have 2,396,450, 485,135, and 485,135 samples. The dropped boundary samples are
not written.

The RNN notebook uses these split CSV files. It does not need the optional
pickle output.

`rnn_data.load_split` returns `X` (sequence columns, `(samples, window, 7)`),
`C` (target-hour columns, `(samples, 11)`; zero columns for older splits), `y`,
and the column names. It caches them as `.npy` files in `.rnn-cache` and reuses
that cache while it is newer than the split CSVs.

`--pickle PATH` is optional. It needs NumPy. It writes one dict with `float32`
arrays: `X_train`, `X_val`, and `X_test` with shape `(samples, window, 7)`;
`y_*` with shape `(samples, 2)`; `C_*` with the target-hour columns;
`ids_*` with the `sample_id` values; and `feature_names`, `context_names`,
`target_names`, and `window`. The file is about 2.2 GB for
`--window 24` and needs about the same amount of RAM to load.

Features are not scaled. Fit any scaler on the training data only.

## Current output counts

The current filtered files contain 8,457,981 BIXI trips, 60 work records,
57 linked impacts, 1,701 metro incidents (STM file downloaded in November 2026;
an earlier copy had 1,538), and 2,952 weather hours. The current hourly dataset
contains 1,169 stations and 3,450,888 station-hour rows. Weather is missing for
the final three hours of August 31; those cells are empty.

In the hourly dataset, 5.1% of rows have at least one work site within 500 m
(45.1% within 2 km), and 0.63% of rows (21,721 rows, 424 stations) fall during
a nearby metro interruption. During those hours, departures are 10% above the
average for the same station, hour, and day type.

## Visualize hourly data

Run from the repository root:

```sh
python3 visualize-station-hour-data.py
```

The script reads the hourly CSV in one streaming pass and writes three SVG files
to the repository's `assets/` directory:

- `stations-zero-activite-par-heure.svg`: hourly percentage with zero arrivals and zero departures on August 1, 2025.
- `stations-zero-activite-deux-heures.svg`: hourly percentage with zero arrivals and departures in this hour and the previous hour on August 1, 2025. The first hour is excluded.
- `deplacements-par-conditions.svg`: departure and arrival totals grouped by `soleil`, `chaud`, `pluie`, and nearby `travaux`, each grouped by flag value 0 or 1. Missing weather flags are excluded.

The conditions chart labels each `chaud` group with the median threshold.
`chaud=0` means below the median; `chaud=1` means at or above the median.
`travaux=1` means active works within 2 km.

## Train and compare the LSTM models

```sh
python3 run-experiments.py
python3 show-results.py --pluie
```

`run-experiments.py` trains two LSTM models, three seeds each (0, 1, 2), for 10
epochs. Both use 32 hidden units, batch 256, and Adam with a learning rate of
1e-3. Each run keeps the epoch with the lowest validation loss and evaluates it
once on the test split. About 5 minutes per run on an RTX 3050 GPU.

| Model | Inputs | Output layer |
| --- | --- | --- |
| `LSTM_initial` | The seven window features of the first RNN | Linear |
| `B_prevision` | Window arrivals and departures; target-hour calendar (`heure_du_jour`, `jour_semaine`, `ferie`) and weather with simulated forecast errors | 32-unit ReLU layer |

`B_prevision` combines the LSTM summary of the window with the target-hour
variables in its output layer. Its weather has simulated errors in all three
splits, so the model trains and is tested on forecast-like values. The error is
drawn once per hour and shared by all stations: temperature ±1.5 °C, wind
±5 km/h, humidity ±8 % (standard deviations), cloud cover ±1.5 oktas (rounded,
0–8). Rain is missed in 30% of rainy hours, 0.5 mm is announced in 5% of dry
hours, and rain amounts get a log-normal factor (σ = 0.5). These errors are
simulated, not taken from archived forecasts.

Target-hour variables are encoded with training statistics only: sine and cosine
for hour and weekday, a weekend flag, log1p for rain, and standardization for
the other values. Variable groups are defined in `FEATURE_GROUPS` in
`rnn_baseline.py`.

Results go to `results/lstm/`:

| File | Content |
| --- | --- |
| `experiences.csv` | One row per run, plus the `persistance` (repeat the last hour) and `veille` (same hour the day before) baselines. |
| `historiques.json` | Training and validation loss per epoch. |
| `modeles/<model>_graine<seed>.pt` | Selected weights, configuration, and context scaler of each run. |
| `etude-variables.csv` | Test scores of the earlier variable-group runs (5 and 10 epochs, no saved models), used by two charts. |

The CSV has MAE and RMSE per target, the share of exact rounded predictions,
the share within one trip, and the MAE on dry hours, rainy hours, the hours when
rain starts or stops, and hours with a nearby metro interruption.
`show-results.py` prints the mean over seeds.

Current results (test split, mean of three seeds, departures):

| Model | MAE | RMSE | Exact | Within ±1 | MAE when raining (both targets) |
| --- | --- | --- | --- | --- | --- |
| `LSTM_initial` | 1.266 | 2.446 | 50.3% | 65.8% | 1.077 |
| `B_prevision` | 1.204 | 2.336 | 51.6% | 67.0% | 1.013 |
| Repeat last hour | 1.649 | 3.200 | 46.7% | 66.9% | 1.269 |

## Charts

```sh
python3 make-figures.py --png
```

`make-figures.py` writes SVG charts (and PNG copies with `--png`) to
`assets/lstm/`. It loads the saved models and runs them on the test split; it
does not retrain anything. It takes under a minute on a GPU.

| Chart | Content |
| --- | --- |
| `lstm-test-mae` | Test MAE for arrivals and departures. |
| `lstm-test-accuracy`, `lstm-test-raw-within-1` | Share of exact rounded predictions and share within one trip. |
| `lstm-training-log-mse`, `lstm-validation-log-mse` | Learning curves for each seed, and the validation mean with its min-max band. |
| `lstm-validation-vs-test` | Best validation loss against test MAE, one point per run. |
| `lstm-variable-groups` | Five-epoch runs adding one variable group at a time. Only target-hour weather gives a clear gain. |
| `lstm-forecast-vs-exact-weather` | Ten-epoch runs: exact target-hour weather, which is not known in advance, against the simulated forecast. |
| `lstm-mae-by-condition` | MAE on dry hours, rainy hours, rain starts, rain stops, and metro outages. |
| `lstm-mae-by-hour` | Departure MAE by hour of day, with mean demand. |
| `lstm-station-departures` | Actual and predicted departures at the busiest test station over four days. |

The first six follow the RNN charts of the `rnn-optimise` branch. The
variable-group and forecast charts read `results/lstm/etude-variables.csv`; they
are skipped if the file is missing. On those two charts the MAE axis does not
start at 0.
