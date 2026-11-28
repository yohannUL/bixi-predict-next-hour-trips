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
| `Incidents métro.xls` | Metro incident records. Exploratory data only; not used in the BIXI model dataset. |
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
| `arrivees_cette_heure`, `departs_cette_heure` | Targets: trip counts in the current hour. |

Metro incidents do not set `travaux`. A future metro feature could identify
delay, partial service interruption, or station-closure records. Exclude
unrelated customer and security incidents. Keep this feature separate from
road-work data.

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

`--pickle PATH` is optional. It needs NumPy. It writes one dict with `float32`
arrays: `X_train`, `X_val`, and `X_test` with shape `(samples, window, 7)`;
`y_*` with shape `(samples, 2)`; `ids_*` with the `sample_id` values; and
`feature_names`, `target_names`, and `window`. The file is about 2.2 GB for
`--window 24` and needs about the same amount of RAM to load.

Features are not scaled. Fit any scaler on the training data only.

## Current output counts

The current filtered files contain 8,457,981 BIXI trips, 60 work records,
57 linked impacts, 1,538 metro incidents, and 2,952 weather hours. The current
hourly dataset contains 1,169 stations and 3,450,888 station-hour rows. Weather
is missing for the final three hours of August 31; those cells are empty.

## Compare vanilla RNN configurations

Run from the repository root after creating the 24-hour splits:

```sh
python3 compare_rnn.py --epochs 10
```

The search uses the same chronological training and validation rows for each candidate. It compares 6, 12, and 24-hour suffix windows; then hidden sizes 16, 32, and 64 with one or two vanilla RNN layers for the best window; then learning rates `0.0003`, `0.001`, and `0.003` for the best architecture. Each candidate has the same batch size, epoch budget, and seed. Candidate checkpoints are selected by mean validation MAE in trip-count units. The test split is not loaded by the comparison command.

JSON metrics and model checkpoints are saved under `results/rnn-optimise/` (ignored by Git). Each JSON record contains the configuration, seed, device, selected epoch, validation metrics, persistence-baseline metrics, learning curves, and training time. Re-run with the same settings to replace that configuration's result. Use `--window`, `--hidden-size`, `--layers`, and `--learning-rate` to change the search candidates. Lower `--epochs` only for a smoke run; do not use smoke-run results to rank final candidates.

Progress is printed with timestamps and appended to `results/rnn-optimise/training.log`. Logs show split loading, each stage and candidate, epoch and batch progress, validation MAE, elapsed time, estimated time remaining, and saved result paths. Use `tail -f results/rnn-optimise/training.log` in a second terminal to watch progress. Use `--log-file PATH` to select a different log file. `--quiet` disables console logs but keeps the file log.

The notebook `notebooks/train_rnn.ipynb` displays saved experiment comparisons. A previous test result has already been viewed, so use validation results for selection and treat any new test comparison as exploratory.

## Evaluate and visualize saved RNN runs

The previous test split was already viewed. For an all-checkpoint descriptive test comparison, explicitly confirm test reuse:

```sh
python3 visualize_rnn_results.py --evaluate-test-all
```

The script evaluates every saved checkpoint whose recorded train and validation CSV fingerprints match the current split files. It calculates the repeat-last-hour baseline and writes a CSV and JSON report plus SVG charts in `assets/`: raw within-±1% accuracy, test MAE, test exact/within-±1 rates, training/validation log-MSE, validation MAE, and validation-versus-test MAE. The full metric table remains in CSV and JSON. The test set is not used to select a model; do not treat these scores as unbiased confirmation.

To regenerate all SVGs from an existing evaluation report, without loading test data or running models again:

```sh
python3 visualize_rnn_results.py \
  --from-evaluation results/rnn-optimise/visualization/test-evaluation-c73c1cf6579f.json
```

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
