#!/usr/bin/env python3
"""Evaluate saved vanilla-RNN runs on test data and plot validation/test results."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rnn_baseline import BixiRNN, RNNConfig
from rnn_data import SplitData, load_split
from rnn_experiments import (
    configure_experiment_logging,
    load_experiment_results,
    predict_counts,
    select_window,
)
from rnn_metrics import count_metrics


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _metric_row(
    model_name: str,
    stage: str,
    window: int | str,
    config: dict[str, Any] | None,
    target: str,
    metrics: dict[str, Any],
    target_index: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "Model": model_name,
        "Search stage": stage,
        "Window": window,
        "Target": target,
    }
    if config:
        row.update(
            {
                "Layers": config["num_layers"],
                "Hidden size": config["hidden_size"],
                "Dropout": config["dropout"],
                "Learning rate": config["learning_rate"],
                "Batch size": config["batch_size"],
                "Epochs": config["epochs"],
            }
        )
    for metric_name, metric_values in metrics.items():
        if isinstance(metric_values, list):
            row[metric_name] = metric_values[target_index]
        else:
            row[metric_name] = metric_values
    return row


def _evaluate_checkpoint(
    result: dict[str, Any],
    test_data: SplitData,
    device: torch.device,
    logger: logging.Logger | None = None,
) -> tuple[str, dict[str, Any]]:
    config = RNNConfig(**result["model_config"])
    window = int(result["window"])
    model = BixiRNN(input_size=len(test_data.feature_names), config=config).to(device)
    checkpoint_path = Path(result["checkpoint"])
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model_test_data = select_window(test_data, window)
    label = (
        f"W{window}-L{config.num_layers}-H{config.hidden_size}"
        f"-LR{config.learning_rate:g} [{result.get('search_stage', 'single')}]"
    )
    predictions = predict_counts(
        model,
        model_test_data,
        batch_size=config.batch_size,
        device=device,
        logger=logger,
        label=f"{result.get('search_stage', 'run')} test prediction {label}",
    )
    metrics = count_metrics(np.asarray(model_test_data.y), predictions)
    return label, {
        "model": label,
        "search_stage": result.get("search_stage", "single"),
        "window": window,
        "model_config": result["model_config"],
        "seed": result["seed"],
        "best_epoch": result["best_epoch"],
        "validation_mean_mae": result["best_validation_mae"],
        "validation_metrics": result["validation_metrics"],
        "history": result["history"],
        "test_metrics": _json_safe(metrics),
        "checkpoint": str(checkpoint_path),
    }


def _plot_raw_within_one(
    evaluated: list[dict[str, Any]],
    persistence_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot only the raw-count ±1 accuracy for arrivals and departures."""
    ranked = sorted(evaluated, key=lambda item: item["validation_mean_mae"])
    labels = [item["model"] for item in ranked] + ["Repeat last hour"]
    arrivals_within = [item["test_metrics"]["Within ±1 (%)"][0] for item in ranked]
    departures_within = [item["test_metrics"]["Within ±1 (%)"][1] for item in ranked]
    arrivals_within.append(float(persistence_metrics["Within ±1 (%)"][0]))
    departures_within.append(float(persistence_metrics["Within ±1 (%)"][1]))

    x = np.arange(len(labels))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 1.1), 7))
    axis.bar(x - width / 2, arrivals_within, width, label="Arrivals raw ±1%")
    axis.bar(x + width / 2, departures_within, width, label="Departures raw ±1%")
    axis.set_title("Test raw within-±1 accuracy by checkpoint (ordered by validation MAE)")
    axis.set_ylabel("Samples within one trip (%)")
    axis.set_ylim(0, 100)
    axis.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_learning_curves(
    results: list[dict[str, Any]],
    log_mse_path: Path,
    mae_path: Path,
) -> None:
    """Save training/validation log-MSE and validation-MAE charts as SVG."""
    figure, axis = plt.subplots(figsize=(12, 7))
    for result in results:
        history = result["history"]
        label = (
            f"W{result['window']}-L{result['model_config']['num_layers']}"
            f"-H{result['model_config']['hidden_size']}-LR{result['model_config']['learning_rate']:g}"
        )
        epochs = np.arange(1, len(history["train_log_mse"]) + 1)
        axis.plot(epochs, history["train_log_mse"], linewidth=1, alpha=0.65, label=f"{label} train")
        axis.plot(epochs, history["validation_log_mse"], linewidth=1, linestyle="--", label=f"{label} val")
    axis.set_title("Training and validation log-MSE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Log-MSE")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(log_mse_path, format="svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 7))
    for result in results:
        history = result["history"]
        label = (
            f"W{result['window']}-L{result['model_config']['num_layers']}"
            f"-H{result['model_config']['hidden_size']}-LR{result['model_config']['learning_rate']:g}"
        )
        epochs = np.arange(1, len(history["validation_mae"]) + 1)
        axis.plot(epochs, history["validation_mae"], marker=".", linewidth=1.2, label=label)
    axis.set_title("Validation mean count MAE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MAE (trips; lower is better)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(mae_path, format="svg")
    plt.close(figure)


def _plot_test_mae(evaluated: list[dict[str, Any]], persistence_metrics: dict[str, Any], output_path: Path) -> None:
    ranked = sorted(evaluated, key=lambda item: item["validation_mean_mae"])
    labels = [item["model"] for item in ranked] + ["Repeat last hour"]
    arrivals = [item["test_metrics"]["MAE"][0] for item in ranked]
    departures = [item["test_metrics"]["MAE"][1] for item in ranked]
    arrivals.append(float(persistence_metrics["MAE"][0]))
    departures.append(float(persistence_metrics["MAE"][1]))
    x = np.arange(len(labels))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 1.1), 7))
    axis.bar(x - width / 2, arrivals, width, label="Arrivals")
    axis.bar(x + width / 2, departures, width, label="Departures")
    axis.set_title("Test MAE by checkpoint (ordered by validation MAE)")
    axis.set_ylabel("MAE (trips; lower is better)")
    axis.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, format="svg")
    plt.close(figure)


def _plot_accuracy_rates(
    evaluated: list[dict[str, Any]],
    persistence_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    ranked = sorted(evaluated, key=lambda item: item["validation_mean_mae"])
    labels = [item["model"] for item in ranked] + ["Repeat last hour"]
    rates = {
        "Arrivals exact": [item["test_metrics"]["Exact (%)"][0] for item in ranked],
        "Arrivals raw ±1": [item["test_metrics"]["Within ±1 (%)"][0] for item in ranked],
        "Departures exact": [item["test_metrics"]["Exact (%)"][1] for item in ranked],
        "Departures raw ±1": [item["test_metrics"]["Within ±1 (%)"][1] for item in ranked],
    }
    rates["Arrivals exact"].append(float(persistence_metrics["Exact (%)"][0]))
    rates["Arrivals raw ±1"].append(float(persistence_metrics["Within ±1 (%)"][0]))
    rates["Departures exact"].append(float(persistence_metrics["Exact (%)"][1]))
    rates["Departures raw ±1"].append(float(persistence_metrics["Within ±1 (%)"][1]))
    x = np.arange(len(labels))
    width = 0.19
    figure, axis = plt.subplots(figsize=(max(13, len(labels) * 1.2), 7))
    for index, (label, values) in enumerate(rates.items()):
        axis.bar(x + (index - 1.5) * width, values, width, label=label)
    axis.set_title("Test exact and raw within-±1 rates")
    axis.set_ylabel("Samples (%)")
    axis.set_ylim(0, 100)
    axis.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    axis.legend(ncol=2)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, format="svg")
    plt.close(figure)


def _plot_validation_vs_test(evaluated: list[dict[str, Any]], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 7))
    for item in evaluated:
        test_mae = float(np.mean(item["test_metrics"]["MAE"]))
        validation_mae = float(item["validation_mean_mae"])
        axis.scatter(validation_mae, test_mae, s=65)
        axis.annotate(item["model"], (validation_mae, test_mae), xytext=(5, 4), textcoords="offset points", fontsize=8)
    values = [
        value
        for item in evaluated
        for value in (item["validation_mean_mae"], float(np.mean(item["test_metrics"]["MAE"])))
    ]
    low, high = min(values), max(values)
    axis.plot([low, high], [low, high], linestyle="--", color="gray", linewidth=1)
    axis.set_title("Validation vs test mean MAE (test scores are descriptive only)")
    axis.set_xlabel("Validation mean MAE (trips)")
    axis.set_ylabel("Test mean MAE (trips)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, format="svg")
    plt.close(figure)


def evaluate_saved_runs(
    results_dir: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    *,
    device: str | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Evaluate every matching saved checkpoint on test, then save tables and plots."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    results = load_experiment_results(results_dir)
    if not results:
        raise FileNotFoundError(f"No saved experiment JSON files found in {results_dir}.")

    train_data = load_split(split_dir, "train")
    val_data = load_split(split_dir, "val")
    test_data = load_split(split_dir, "test")
    matching = [
        result
        for result in results
        if result.get("train_source_fingerprint") == train_data.source_fingerprint
        and result.get("validation_source_fingerprint") == val_data.source_fingerprint
    ]
    if not matching:
        raise ValueError("No saved runs match the current train/validation CSV files.")
    for result in matching:
        if not Path(result["checkpoint"]).is_file():
            raise FileNotFoundError(f"Checkpoint is missing: {result['checkpoint']}")

    selected_device = torch.device(device) if device else torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    test_key = (test_data.source_fingerprint or "unknown")[:12]
    evaluated: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, result in enumerate(matching, start=1):
        if logger is not None:
            logger.info(
                "Test evaluation %s/%s: window=%sh layers=%s hidden=%s lr=%g; validation mean MAE=%.4f",
                index,
                len(matching),
                result["window"],
                result["model_config"]["num_layers"],
                result["model_config"]["hidden_size"],
                result["model_config"]["learning_rate"],
                result["best_validation_mae"],
            )
        label, evaluation = _evaluate_checkpoint(result, test_data, selected_device, logger)
        evaluated.append(evaluation)
        if logger is not None:
            logger.info(
                "%s complete: test arrivals MAE=%.4f; departures MAE=%.4f",
                label,
                evaluation["test_metrics"]["MAE"][0],
                evaluation["test_metrics"]["MAE"][1],
            )

    if logger is not None:
        logger.info("Calculating repeat-last-hour baseline on test data")
    last_indices = [test_data.feature_names.index(name) for name in ("arrivees", "departs")]
    persistence = np.asarray(test_data.X[:, -1, last_indices], dtype=np.float32)
    persistence_metrics = _json_safe(count_metrics(np.asarray(test_data.y), persistence))
    ranked = sorted(evaluated, key=lambda item: item["validation_mean_mae"])
    rows = []
    for item in ranked:
        config = item["model_config"]
        for target_index, target_name in enumerate(test_data.target_names):
            rows.append(
                _metric_row(
                    item["model"], item["search_stage"], item["window"], config,
                    target_name, item["test_metrics"], target_index,
                )
            )
    for target_index, target_name in enumerate(test_data.target_names):
        rows.append(
            _metric_row(
                "Repeat last hour", "baseline", "reference", None, target_name,
                persistence_metrics, target_index,
            )
        )

    artifact_base = f"test-evaluation-{test_key}"
    json_path = output_dir / f"{artifact_base}.json"
    csv_path = output_dir / f"{artifact_base}.csv"
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = {
        "raw_within_1_svg": assets_dir / f"rnn-test-raw-within-1-{test_key}.svg",
        "test_mae_svg": assets_dir / f"rnn-test-mae-{test_key}.svg",
        "test_accuracy_svg": assets_dir / f"rnn-test-accuracy-{test_key}.svg",
        "learning_curves_svg": assets_dir / f"rnn-learning-curves-{test_key}.svg",
        "validation_vs_test_svg": assets_dir / f"rnn-validation-vs-test-{test_key}.svg",
    }
    payload = {
        "note": "Test results are descriptive only. This test set has been viewed before; do not use it to select or tune models.",
        "test_source_fingerprint": test_data.source_fingerprint,
        "test_samples": len(test_data.X),
        "device": str(selected_device),
        "evaluated_runs": ranked,
        "persistence_metrics": persistence_metrics,
        "evaluation_seconds": time.perf_counter() - started,
    }
    if logger is not None:
        logger.info("Saving test metric tables and comparison plots")
    json_path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(_json_safe(rows))

    _plot_raw_within_one(ranked, persistence_metrics, plot_paths["raw_within_1_svg"])
    _plot_test_mae(ranked, persistence_metrics, plot_paths["test_mae_svg"])
    _plot_accuracy_rates(ranked, persistence_metrics, plot_paths["test_accuracy_svg"])
    _plot_learning_curves(
        matching,
        assets_dir / f"rnn-training-log-mse-{test_key}.svg",
        assets_dir / f"rnn-validation-mae-{test_key}.svg",
    )
    _plot_validation_vs_test(ranked, plot_paths["validation_vs_test_svg"])
    paths = {
        "json": json_path,
        "csv": csv_path,
        **plot_paths,
        "training_log_mse_svg": assets_dir / f"rnn-training-log-mse-{test_key}.svg",
        "validation_mae_svg": assets_dir / f"rnn-validation-mae-{test_key}.svg",
    }
    if logger is not None:
        logger.info("Evaluated %s saved checkpoints on %s test samples", len(ranked), f"{len(test_data.X):,}")
        logger.info("Evaluation and visualization artifacts: %s", output_dir)
        for label, path in paths.items():
            logger.info("%s: %s", label, path)
    return paths


def regenerate_svg_from_evaluation(
    evaluation_json: str | Path,
    *,
    logger: logging.Logger | None = None,
) -> Path:
    """Create the raw ±1% SVG in assets from a report, without test inference."""
    evaluation_json = Path(evaluation_json)
    payload = json.loads(evaluation_json.read_text(encoding="utf-8"))
    test_key = (payload.get("test_source_fingerprint") or "unknown")[:12]
    output_dir = ROOT / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_by_checkpoint = {
        result["checkpoint"]: result
        for result in load_experiment_results(ROOT / "results/rnn-optimise")
    }
    evaluated_runs = []
    for evaluated in payload["evaluated_runs"]:
        source_result = results_by_checkpoint.get(evaluated["checkpoint"])
        if source_result is not None:
            evaluated = {**source_result, **evaluated}
        evaluated_runs.append(evaluated)
    paths = {
        "raw_within_1_svg": output_dir / f"rnn-test-raw-within-1-{test_key}.svg",
        "test_mae_svg": output_dir / f"rnn-test-mae-{test_key}.svg",
        "test_accuracy_svg": output_dir / f"rnn-test-accuracy-{test_key}.svg",
        "training_log_mse_svg": output_dir / f"rnn-training-log-mse-{test_key}.svg",
        "validation_mae_svg": output_dir / f"rnn-validation-mae-{test_key}.svg",
        "validation_vs_test_svg": output_dir / f"rnn-validation-vs-test-{test_key}.svg",
    }
    _plot_raw_within_one(
        evaluated_runs,
        payload["persistence_metrics"],
        paths["raw_within_1_svg"],
    )
    _plot_test_mae(evaluated_runs, payload["persistence_metrics"], paths["test_mae_svg"])
    _plot_accuracy_rates(evaluated_runs, payload["persistence_metrics"], paths["test_accuracy_svg"])
    if all("history" in result for result in evaluated_runs):
        _plot_learning_curves(
            evaluated_runs,
            paths["training_log_mse_svg"],
            paths["validation_mae_svg"],
        )
    _plot_validation_vs_test(evaluated_runs, paths["validation_vs_test_svg"])
    if logger is not None:
        for name, path in paths.items():
            if path.exists():
                logger.info("Created %s: %s", name, path)
        logger.info("No model checkpoint or test sample was evaluated.")
    return paths["raw_within_1_svg"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/rnn-optimise")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "datasets/bixi-sequences-fenetre-24h-split")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rnn-optimise/visualization")
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps; default selects automatically")
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument(
        "--from-evaluation",
        type=Path,
        default=None,
        help="Regenerate the SVG from an existing evaluation JSON without rerunning models.",
    )
    parser.add_argument(
        "--evaluate-test-all",
        action="store_true",
        help="Required acknowledgement: evaluate every saved checkpoint on the previously viewed test set.",
    )
    args = parser.parse_args()
    if args.evaluate_test_all == (args.from_evaluation is not None):
        parser.error("Choose exactly one: --evaluate-test-all or --from-evaluation PATH.")

    log_path = args.log_file or args.output_dir / "visualization.log"
    logger = configure_experiment_logging(log_path, name="bixi.rnn.visualization")
    if args.from_evaluation is not None:
        regenerate_svg_from_evaluation(args.from_evaluation, logger=logger)
        return
    logger.info("Loading saved search results from %s", args.results_dir)
    logger.info("Test evaluation includes every matching saved checkpoint; it does not select a winner.")
    evaluate_saved_runs(
        args.results_dir,
        args.split_dir,
        args.output_dir,
        device=args.device,
        logger=logger,
    )


if __name__ == "__main__":
    main()
