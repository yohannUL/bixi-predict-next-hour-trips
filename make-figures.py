#!/usr/bin/env python3
"""Draw the LSTM result charts (SVG) from the saved runs in results/lstm.

The first six charts follow the RNN charts of the rnn-optimise branch (test MAE, exact and
within-one rates, learning curves, validation vs test). The others show what is specific to
the LSTM work: the variable-group study, perfect weather vs simulated forecast, errors by
weather condition and by hour, and one station's departures over a few days.

The saved models are only evaluated on the test split here; nothing is retrained.

Usage:
    python make-figures.py
    python make-figures.py --png        # also writes PNG copies (posters, slides)
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rnn_baseline import BixiRNN, ContextEncoder, RNNConfig, select_features
from rnn_data import load_split

ROOT = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("run_experiments", ROOT / "run-experiments.py")
experiments = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiments)

MODELS = ("LSTM_initial", "B_prevision")
LABELS = {
    "LSTM_initial": "LSTM (7 RNN features)",
    "B_prevision": "LSTM + calendar + forecast",
    "persistance": "Repeat last hour",
    "veille": "Same hour yesterday",
}
COLORS = {"LSTM_initial": "C0", "B_prevision": "C1", "persistance": "0.55"}
STUDY_LABELS = {
    "A0": "History only",
    "A": "History + calendar",
    "B": "+ exact target-hour weather",
    "B_decalee": "+ lagged weather (window)",
    "C": "+ road work",
    "D": "+ metro outages",
    "E": "+ everything",
    "B_prevision": "+ forecast weather (noisy)",
}
CONDITIONS = {
    "mae_sec": "Dry hour",
    "mae_pluie": "Rainy hour",
    "mae_debut_pluie": "Rain starts",
    "mae_fin_pluie": "Rain stops",
    "mae_panne_metro": "Metro outage\n(within 500 m)",
}


def save(figure, path, png):
    figure.tight_layout()
    figure.savefig(path.with_suffix(".svg"), format="svg")
    if png:
        figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)
    print("wrote", path.with_suffix(".svg").relative_to(ROOT))


def bar_labels(axis, bars, fmt="{:.3f}", tops=None):
    """Write each bar's value above it (above its error bar when ``tops`` is given)."""
    tops = [bar.get_height() for bar in bars] if tops is None else list(tops)
    for bar, top in zip(bars, tops):
        axis.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, top),
                      xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)


# ---------- charts in the style of the rnn-optimise branch ----------

def plot_test_mae(summary, out, png):
    labels = [LABELS[name] for name in summary.index]
    x = np.arange(len(labels))
    width = 0.38
    figure, axis = plt.subplots(figsize=(10, 6))
    bar_labels(axis, axis.bar(x - width / 2, summary.mae_arrivees, width, label="Arrivals"))
    bar_labels(axis, axis.bar(x + width / 2, summary.mae_departs, width, label="Departures"))
    axis.set_title("Test MAE (mean of 3 seeds)")
    axis.set_ylabel("MAE (trips; lower is better)")
    axis.set_xticks(x, labels)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save(figure, out / "lstm-test-mae", png)


def plot_accuracy(summary, out, png, within_only=False):
    labels = [LABELS[name] for name in summary.index]
    rates = {"Arrivals raw ±1": summary.a1_arrivees_pct, "Departures raw ±1": summary.a1_departs_pct}
    if not within_only:
        rates = {"Arrivals exact": summary.exact_arrivees_pct, **rates,
                 "Departures exact": summary.exact_departs_pct}
        rates = {key: rates[key] for key in ("Arrivals exact", "Arrivals raw ±1",
                                             "Departures exact", "Departures raw ±1")}
    x = np.arange(len(labels))
    width = 0.8 / len(rates)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (label, values) in enumerate(rates.items()):
        bars = axis.bar(x + (index - (len(rates) - 1) / 2) * width, values, width, label=label)
        bar_labels(axis, bars, "{:.1f}")
    axis.set_title("Test raw within-±1 accuracy" if within_only else "Test exact and raw within-±1 rates")
    axis.set_ylabel("Samples within one trip (%)" if within_only else "Samples (%)")
    axis.set_ylim(0, 100)
    axis.set_xticks(x, labels)
    axis.legend(ncol=2)
    axis.grid(axis="y", alpha=0.25)
    save(figure, out / ("lstm-test-raw-within-1" if within_only else "lstm-test-accuracy"), png)


def plot_learning_curves(histories, out, png):
    figure, axis = plt.subplots(figsize=(10, 6))
    for key, history in sorted(histories.items()):
        name, seed = key.split("/")
        epochs = [step["epoch"] for step in history]
        color = COLORS[name]
        axis.plot(epochs, [step["train"] for step in history], color=color, alpha=0.6, linewidth=1,
                  label=f"{LABELS[name]} seed {seed} train")
        axis.plot(epochs, [step["val"] for step in history], color=color, linestyle="--", linewidth=1,
                  label=f"{LABELS[name]} seed {seed} val")
    axis.set_title("Training and validation log-MSE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Log-MSE")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    save(figure, out / "lstm-training-log-mse", png)

    figure, axis = plt.subplots(figsize=(10, 6))
    for name in MODELS:
        curves = np.array([[step["val"] for step in history]
                           for key, history in histories.items() if key.startswith(f"{name}/")])
        epochs = np.arange(1, curves.shape[1] + 1)
        axis.fill_between(epochs, curves.min(axis=0), curves.max(axis=0), color=COLORS[name], alpha=0.2)
        axis.plot(epochs, curves.mean(axis=0), marker=".", color=COLORS[name], label=f"{LABELS[name]} (mean, min-max)")
    axis.set_title("Validation log-MSE by epoch (3 seeds; the lowest epoch is kept)")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation log-MSE (lower is better)")
    axis.grid(alpha=0.25)
    axis.legend()
    save(figure, out / "lstm-validation-log-mse", png)


def plot_validation_vs_test(runs, out, png):
    figure, axis = plt.subplots(figsize=(8, 6))
    for name in MODELS:
        rows = runs[runs.experience == name]
        test = (rows.mae_arrivees + rows.mae_departs) / 2
        axis.scatter(rows.val_log_mse, test, s=60, color=COLORS[name], label=LABELS[name])
        for val, mae, seed in zip(rows.val_log_mse, test, rows.graine):
            axis.annotate(f"seed {int(seed)}", (val, mae), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axis.set_title("Validation log-MSE vs test mean MAE (test scores are descriptive only)")
    axis.set_xlabel("Best validation log-MSE")
    axis.set_ylabel("Test mean MAE (trips)")
    axis.grid(alpha=0.25)
    axis.legend()
    save(figure, out / "lstm-validation-vs-test", png)


# ---------- charts specific to the LSTM work ----------

def plot_variable_study(study, reference, out, png):
    """Five-epoch study: one variable group added at a time on top of history + calendar."""
    rows = study[study.epochs == 5].groupby("experience")[["mae_departs", "mae_pluie"]].agg(["mean", "min", "max"])
    order = ["A0", "A", "B_decalee", "C", "D", "B", "E"]
    rows = rows.loc[order]
    y = np.arange(len(order))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for axis, metric, title in ((axes[0], "mae_departs", "All test hours (departures)"),
                                (axes[1], "mae_pluie", "Rainy target hours (both targets)")):
        mean = rows[(metric, "mean")]
        error = [mean - rows[(metric, "min")], rows[(metric, "max")] - mean]
        colors = ["C2" if name in ("B", "E") else "C0" for name in order]
        axis.barh(y, mean, xerr=error, color=colors, capsize=3)
        for position, value, top in zip(y, mean, rows[(metric, "max")]):
            axis.annotate(f"{value:.3f}", (top, position), xytext=(5, 0), textcoords="offset points",
                          va="center", fontsize=8)
        axis.axvline(reference[metric], color=COLORS["persistance"], linestyle="--",
                     label=f"{LABELS['persistance']} ({reference[metric]:.3f})")
        low = min(mean.min(), reference[metric])
        axis.set_xlim(low * 0.9, max(mean.max(), reference[metric]) * 1.04)
        axis.set_title(title)
        axis.set_xlabel("Test MAE (trips; mean of 3 seeds, min-max; axis does not start at 0)")
        axis.grid(axis="x", alpha=0.25)
        axis.legend(loc="lower right", fontsize=8)
    axes[0].set_yticks(y, [STUDY_LABELS[name] for name in order])
    axes[0].invert_yaxis()
    figure.suptitle("Adding data sources: weather at the predicted hour is the only clear gain (5 epochs)")
    save(figure, out / "lstm-variable-groups", png)


def plot_forecast_vs_perfect(study, runs, out, png):
    """Ten-epoch runs: exact weather (not available in practice) vs a simulated forecast."""
    ten = study[study.epochs == 10]
    rows = pd.concat([runs[runs.experience == "LSTM_initial"], ten]).groupby("experience")
    order = ["LSTM_initial", "A", "B_prevision", "B", "E"]
    names = {"LSTM_initial": "LSTM\n(7 RNN features)", "A": "History\n+ calendar",
             "B_prevision": "+ forecast\nweather", "B": "+ exact\nweather", "E": "+ everything\n(exact weather)"}
    colors = ["C0", "C0", "C1", "0.7", "0.7"]
    hatches = ["", "", "", "//", "//"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for axis, metric, title in ((axes[0], "mae_departs", "All test hours (departures)"),
                                (axes[1], "mae_pluie", "Rainy target hours (both targets)")):
        mean = rows[metric].mean().loc[order]
        spread = [mean - rows[metric].min().loc[order], rows[metric].max().loc[order] - mean]
        bars = axis.bar(range(len(order)), mean, yerr=spread, color=colors, capsize=3, edgecolor="0.3")
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        bar_labels(axis, bars, tops=rows[metric].max().loc[order])
        axis.set_xticks(range(len(order)), [names[name] for name in order], fontsize=9)
        axis.set_ylim(mean.min() * 0.9, mean.max() * 1.04)
        axis.set_title(title)
        axis.set_ylabel("Test MAE (trips; mean of 3 seeds, min-max)\naxis does not start at 0")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Exact weather (hatched) is not known in advance: "
                    "a simulated forecast keeps about 60% of its gain (10 epochs)")
    save(figure, out / "lstm-forecast-vs-exact-weather", png)


def plot_conditions(summary, out, png):
    names = list(CONDITIONS)
    x = np.arange(len(names))
    width = 0.8 / len(summary)
    figure, axis = plt.subplots(figsize=(11, 6))
    for index, (name, row) in enumerate(summary.iterrows()):
        bars = axis.bar(x + (index - (len(summary) - 1) / 2) * width, row[names], width,
                        color=COLORS[name], label=LABELS[name])
        bar_labels(axis, bars, "{:.2f}")
    axis.set_title("Test MAE by condition at the predicted hour (arrivals and departures pooled)")
    axis.set_ylabel("MAE (trips; lower is better)")
    axis.set_xticks(x, [CONDITIONS[name] for name in names])
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save(figure, out / "lstm-mae-by-condition", png)


def predictions(model_dir, splits, device):
    """Test predictions of every saved model, as {(name, seed): array (n, 2)}."""
    train, _, test = splits
    result = {}
    for path in sorted(model_dir.glob("*_graine*.pt")):
        name, seed = path.stem.rsplit("_graine", 1)
        seed = int(seed)
        saved = torch.load(path, map_location=device, weights_only=False)
        sequence_index, context_index = select_features(saved["groupes"], train.feature_names, train.context_names)
        encoder = ContextEncoder([train.context_names[i] for i in context_index])
        encoder.mean, encoder.std = saved["encoder_mean"], saved["encoder_std"]
        context = (experiments.forecast_context(test, 1000 * seed + 2)
                   if name in experiments.FORECAST_NOISE else None)  # same noise as in training
        x, c = experiments.prepare(test, sequence_index, context_index, encoder, context)
        model = BixiRNN(len(sequence_index), RNNConfig(**saved["config"]), encoder.output_size).to(device)
        model.load_state_dict(saved["state_dict"])
        result[name, seed] = torch.expm1(experiments.predict(model, x, c, device)).clamp_min(0).numpy()
        print(f"predicted {name} seed {seed}")
    return result


def plot_by_hour(test, predicted, out, png):
    actual = np.asarray(test.y)
    hour = np.asarray(test.C[:, test.context_names.index("heure_du_jour")]).astype(int)
    counts = [test.feature_names.index(name) for name in ("arrivees", "departs")]
    persistence = np.asarray(test.X[:, -1, counts], dtype=np.float32)

    def by_hour(error):
        return pd.Series(error).groupby(hour).mean()

    figure, axis = plt.subplots(figsize=(11, 6))
    demand = axis.twinx()
    demand.fill_between(range(24), pd.Series(actual[:, 1]).groupby(hour).mean(), color="0.85", step="mid",
                        label="Mean departures per station")
    demand.set_ylabel("Mean departures per station")
    demand.set_ylim(0, None)
    axis.set_zorder(demand.get_zorder() + 1)
    axis.patch.set_visible(False)
    axis.plot(range(24), by_hour(np.abs(persistence[:, 1] - actual[:, 1])), color=COLORS["persistance"],
              linestyle="--", marker=".", label=LABELS["persistance"])
    for name in MODELS:
        curves = [by_hour(np.abs(p[:, 1] - actual[:, 1])) for (n, _), p in predicted.items() if n == name]
        axis.plot(range(24), np.mean(curves, axis=0), color=COLORS[name], marker=".", label=LABELS[name])
    axis.set_title("Test MAE by hour of the day (departures; mean of 3 seeds)")
    axis.set_xlabel("Hour of the predicted trip (local time)")
    axis.set_ylabel("MAE (trips; lower is better)")
    axis.set_xticks(range(0, 24, 2))
    axis.grid(alpha=0.25)
    lines, labels = axis.get_legend_handles_labels()
    extra, extra_labels = demand.get_legend_handles_labels()
    axis.legend(lines + extra, labels + extra_labels, loc="upper left")
    save(figure, out / "lstm-mae-by-hour", png)


def plot_station(test, predicted, split_dir, sequences, out, png, days=4):
    """Departures at the busiest test station over the first days of the test period."""
    ids = pd.read_csv(split_dir / "y_test.csv", usecols=["sample_id"]).sample_id.to_numpy()
    meta = pd.read_csv(sequences, usecols=["sample_id", "station", "heure_cible"])
    meta = meta.set_index("sample_id").loc[ids]
    actual = np.asarray(test.y)[:, 1]
    station = pd.Series(actual).groupby(meta.station.to_numpy()).sum().idxmax()
    rows = np.flatnonzero(meta.station.to_numpy() == station)
    time = pd.to_datetime(meta.heure_cible.to_numpy()[rows], utc=True).tz_convert("America/Toronto")
    keep = time < time.min() + pd.Timedelta(days=days)
    rows, time = rows[keep], time[keep]
    counts = [test.feature_names.index(name) for name in ("arrivees", "departs")]
    figure, axis = plt.subplots(figsize=(13, 5.5))
    axis.plot(time, actual[rows], color="black", linewidth=1.6, label="Actual")
    axis.plot(time, np.asarray(test.X[rows, -1, counts[1]]), color=COLORS["persistance"], linestyle="--",
              linewidth=1, label=LABELS["persistance"])
    for name in MODELS:
        axis.plot(time, predicted[name, 0][rows, 1], color=COLORS[name], linewidth=1.3, label=f"{LABELS[name]} (seed 0)")
    axis.set_title(f"Departures per hour at {station} (busiest test station), first {days} test days")
    axis.set_ylabel("Departures in the hour")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    figure.autofmt_xdate()
    save(figure, out / "lstm-station-departures", png)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resultats", type=Path, default=ROOT / "results" / "lstm")
    parser.add_argument("--splits", type=Path, default=experiments.SPLIT_DIR)
    parser.add_argument("--sequences", type=Path, default=ROOT / "datasets" / "bixi-sequences-fenetre-24h.csv")
    parser.add_argument("--sortie", type=Path, default=ROOT / "assets" / "lstm")
    parser.add_argument("--png", action="store_true", help="also write PNG copies")
    parser.add_argument("--sans-predictions", action="store_true",
                        help="skip the charts that need the saved models and the test split")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.resultats / "experiences.csv").drop_duplicates(["experience", "graine"], keep="last")
    runs = data[data.experience.isin(MODELS)]
    reference = data[data.experience == "persistance"].iloc[-1]
    summary = runs.groupby("experience").mean(numeric_only=True).loc[list(MODELS)]
    summary.loc["persistance"] = reference[summary.columns].astype(float)
    histories = json.loads((args.resultats / "historiques.json").read_text(encoding="utf-8"))

    plot_test_mae(summary, args.sortie, args.png)
    plot_accuracy(summary, args.sortie, args.png)
    plot_accuracy(summary, args.sortie, args.png, within_only=True)
    plot_learning_curves({k: v for k, v in histories.items() if k.split("/")[0] in MODELS}, args.sortie, args.png)
    plot_validation_vs_test(runs, args.sortie, args.png)
    plot_conditions(summary, args.sortie, args.png)

    study_path = args.resultats / "etude-variables.csv"
    if study_path.exists():
        study = pd.read_csv(study_path)
        plot_variable_study(study, reference, args.sortie, args.png)
        plot_forecast_vs_perfect(study, runs, args.sortie, args.png)

    if not args.sans_predictions:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        splits = tuple(load_split(args.splits, name) for name in ("train", "val", "test"))
        predicted = predictions(args.resultats / "modeles", splits, device)
        plot_by_hour(splits[2], predicted, args.sortie, args.png)
        if args.sequences.exists():
            plot_station(splits[2], predicted, args.splits, args.sequences, args.sortie, args.png)


if __name__ == "__main__":
    main()
