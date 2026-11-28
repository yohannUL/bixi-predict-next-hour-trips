#!/usr/bin/env python3
"""Reusable training and result recording for vanilla RNN experiments."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rnn_baseline import BixiRNN, RNNConfig, predictions_to_counts, transform_inputs, transform_targets
from rnn_data import SplitData
from rnn_metrics import count_metrics


def configure_experiment_logging(
    log_path: str | Path,
    *,
    console: bool = True,
    name: str = "bixi.rnn.experiments",
) -> logging.Logger:
    """Write timestamped progress to a log file and optionally the console."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    return logger


def _log_batch_progress(
    logger: logging.Logger | None,
    *,
    label: str,
    completed: int,
    total: int,
    started: float,
    last_logged_at: float,
    loss_sum: float,
    samples_seen: int,
    loss_label: str = "log-MSE",
) -> float:
    if logger is None:
        return last_logged_at
    now = time.perf_counter()
    interval = max(1, math.ceil(total / 10))
    if completed == 1 or completed == total or completed % interval == 0 or now - last_logged_at >= 30:
        elapsed = now - started
        remaining = elapsed / completed * (total - completed)
        mean_loss = loss_sum / max(samples_seen, 1)
        logger.info(
            "%s progress: batch %s/%s (%.1f%%); samples=%s; %s=%.5f; elapsed=%.0fs; ETA=%.0fs",
            label,
            f"{completed:,}",
            f"{total:,}",
            100.0 * completed / total,
            f"{samples_seen:,}",
            loss_label,
            mean_loss,
            elapsed,
            remaining,
        )
        return now
    return last_logged_at


def select_window(data: SplitData, window: int) -> SplitData:
    """Use the newest ``window`` hours without changing sample membership."""
    if window < 1 or window > data.window:
        raise ValueError(f"window must be between 1 and {data.window} hours.")
    return SplitData(
        X=data.X[:, -window:, :],
        y=data.y,
        feature_names=data.feature_names,
        target_names=data.target_names,
        window=window,
        source_fingerprint=data.source_fingerprint,
    )


def _batch_indices(sample_count: int, batch_size: int, rng: np.random.Generator | None = None):
    indices = rng.permutation(sample_count) if rng is not None else np.arange(sample_count)
    for start in range(0, sample_count, batch_size):
        yield indices[start : start + batch_size]


def _train_epoch(
    model: BixiRNN,
    data: SplitData,
    optimizer: torch.optim.Optimizer,
    config: RNNConfig,
    rng: np.random.Generator,
    device: torch.device,
    logger: logging.Logger | None = None,
    label: str = "train",
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = len(data.X)
    total_batches = math.ceil(sample_count / config.batch_size)
    started = time.perf_counter()
    last_logged_at = started
    samples_seen = 0
    for batch_number, indices in enumerate(
        _batch_indices(sample_count, config.batch_size, rng), start=1
    ):
        x = torch.from_numpy(np.asarray(data.X[indices]))
        y = torch.from_numpy(np.asarray(data.y[indices]))
        x = transform_inputs(x, data.feature_names).to(device)
        y = transform_targets(y).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(indices)
        samples_seen += len(indices)
        last_logged_at = _log_batch_progress(
            logger,
            label=label,
            completed=batch_number,
            total=total_batches,
            started=started,
            last_logged_at=last_logged_at,
            loss_sum=total_loss,
            samples_seen=samples_seen,
        )
    return total_loss / sample_count


@torch.no_grad()
def _evaluate(
    model: BixiRNN,
    data: SplitData,
    config: RNNConfig,
    device: torch.device,
    logger: logging.Logger | None = None,
    label: str = "validation",
) -> tuple[dict[str, np.ndarray | float], float]:
    model.eval()
    predictions = np.empty((len(data.X), 2), dtype=np.float32)
    total_loss = 0.0
    total_batches = math.ceil(len(data.X) / config.batch_size)
    started = time.perf_counter()
    last_logged_at = started
    samples_seen = 0
    for batch_number, indices in enumerate(
        _batch_indices(len(data.X), config.batch_size), start=1
    ):
        x = torch.from_numpy(np.asarray(data.X[indices]))
        y = torch.from_numpy(np.asarray(data.y[indices]))
        x = transform_inputs(x, data.feature_names).to(device)
        y = transform_targets(y).to(device)
        log_predictions = model(x)
        loss = F.mse_loss(log_predictions, y)
        total_loss += loss.item() * len(indices)
        samples_seen += len(indices)
        predictions[indices] = predictions_to_counts(log_predictions).cpu().numpy()
        last_logged_at = _log_batch_progress(
            logger,
            label=label,
            completed=batch_number,
            total=total_batches,
            started=started,
            last_logged_at=last_logged_at,
            loss_sum=total_loss,
            samples_seen=samples_seen,
        )
    metrics = count_metrics(np.asarray(data.y), predictions)
    return metrics, total_loss / len(data.X)


@torch.no_grad()
def predict_counts(
    model: BixiRNN,
    data: SplitData,
    *,
    batch_size: int = 256,
    device: torch.device | str | None = None,
    logger: logging.Logger | None = None,
    label: str = "prediction",
) -> np.ndarray:
    """Return nonnegative predictions in original count units."""
    selected_device = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    predictions = np.empty((len(data.X), 2), dtype=np.float32)
    total_batches = math.ceil(len(data.X) / batch_size)
    started = time.perf_counter()
    last_logged_at = started
    samples_seen = 0
    for batch_number, indices in enumerate(_batch_indices(len(data.X), batch_size), start=1):
        x = torch.from_numpy(np.asarray(data.X[indices]))
        x = transform_inputs(x, data.feature_names).to(selected_device)
        predictions[indices] = predictions_to_counts(model(x)).cpu().numpy()
        samples_seen += len(indices)
        last_logged_at = _log_batch_progress(
            logger,
            label=label,
            completed=batch_number,
            total=total_batches,
            started=started,
            last_logged_at=last_logged_at,
            loss_sum=0.0,
            samples_seen=samples_seen,
            loss_label="prediction loss unavailable",
        )
    return predictions


def _json_metrics(metrics: dict[str, np.ndarray | float]) -> dict[str, Any]:
    def json_number(number: float) -> float | None:
        converted = float(number)
        return converted if np.isfinite(converted) else None

    return {
        name: [json_number(number) for number in value.tolist()]
        if isinstance(value, np.ndarray)
        else json_number(value)
        for name, value in metrics.items()
    }


def run_rnn_experiment(
    train_data: SplitData,
    val_data: SplitData,
    *,
    window: int,
    config: RNNConfig = RNNConfig(),
    seed: int = 42,
    device: torch.device | str | None = None,
    verbose: bool = False,
    logger: logging.Logger | None = None,
    candidate_label: str = "RNN",
) -> tuple[BixiRNN, dict[str, Any]]:
    """Train a vanilla RNN and select the checkpoint with lowest validation MAE."""
    if train_data.feature_names != val_data.feature_names:
        raise ValueError("Train and validation feature schemas do not match.")
    if train_data.window != val_data.window:
        raise ValueError("Train and validation source windows do not match.")
    if (
        train_data.source_fingerprint is not None
        and train_data.source_fingerprint == val_data.source_fingerprint
    ):
        raise ValueError("Train and validation must use different split data.")
    if len(train_data.X) == 0 or len(val_data.X) == 0:
        raise ValueError("Train and validation splits must contain samples.")

    train = select_window(train_data, window)
    validation = select_window(val_data, window)
    selected_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BixiRNN(input_size=len(train.feature_names), config=config).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: dict[str, list[float]] = {
        "train_log_mse": [],
        "validation_log_mse": [],
        "validation_mae": [],
        "validation_arrivals_mae": [],
        "validation_departures_mae": [],
    }
    best_mae = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()
    if logger is not None:
        logger.info(
            "%s started: window=%sh; layers=%s; hidden=%s; dropout=%s; batch=%s; lr=%s; epochs=%s; seed=%s; device=%s; train=%s; validation=%s",
            candidate_label,
            window,
            config.num_layers,
            config.hidden_size,
            config.dropout,
            config.batch_size,
            config.learning_rate,
            config.epochs,
            seed,
            selected_device,
            f"{len(train.X):,}",
            f"{len(validation.X):,}",
        )

    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        epoch_label = f"{candidate_label} epoch {epoch}/{config.epochs} train"
        if logger is not None:
            logger.info("%s started", epoch_label)
        train_loss = _train_epoch(
            model, train, optimizer, config, rng, selected_device,
            logger=logger, label=epoch_label,
        )
        validation_label = f"{candidate_label} epoch {epoch}/{config.epochs} validation"
        if logger is not None:
            logger.info("%s started", validation_label)
        metrics, validation_loss = _evaluate(
            model, validation, config, selected_device,
            logger=logger, label=validation_label,
        )
        mean_mae = float(np.mean(metrics["MAE"]))
        history["train_log_mse"].append(train_loss)
        history["validation_log_mse"].append(validation_loss)
        history["validation_mae"].append(mean_mae)
        history["validation_arrivals_mae"].append(float(metrics["MAE"][0]))
        history["validation_departures_mae"].append(float(metrics["MAE"][1]))
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        if verbose:
            print(
                f"Epoch {epoch}/{config.epochs}: train log-MSE={train_loss:.5f}; "
                f"validation MAE={mean_mae:.5f}"
            )
        if logger is not None:
            logger.info(
                "%s epoch %s/%s complete: train log-MSE=%.5f; validation log-MSE=%.5f; validation arrivals MAE=%.4f; departures MAE=%.4f; mean MAE=%.4f; best MAE=%.4f (epoch %s); duration=%.1fs",
                candidate_label,
                epoch,
                config.epochs,
                train_loss,
                validation_loss,
                metrics["MAE"][0],
                metrics["MAE"][1],
                mean_mae,
                best_mae,
                best_epoch,
                time.perf_counter() - epoch_started,
            )


    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    validation_metrics, validation_log_mse = _evaluate(model, validation, config, selected_device)
    count_indices = [train.feature_names.index(name) for name in ("arrivees", "departs")]
    persistence = np.asarray(validation.X[:, -1, count_indices], dtype=np.float32)
    persistence_metrics = count_metrics(np.asarray(validation.y), persistence)
    result: dict[str, Any] = {
        "architecture": "vanilla_rnn",
        "window": window,
        "model_config": asdict(config),
        "seed": seed,
        "train_source_fingerprint": train_data.source_fingerprint,
        "validation_source_fingerprint": val_data.source_fingerprint,
        "device": str(selected_device),
        "best_epoch": best_epoch,
        "best_validation_mae": best_mae,
        "validation_log_mse": validation_log_mse,
        "validation_metrics": _json_metrics(validation_metrics),
        "persistence_validation_metrics": _json_metrics(persistence_metrics),
        "history": history,
        "training_seconds": time.perf_counter() - started,
    }
    if logger is not None:
        logger.info(
            "%s training complete: best epoch=%s; validation MAE=%.4f; duration=%.1fs",
            candidate_label,
            best_epoch,
            best_mae,
            result["training_seconds"],
        )
    return model, result


def save_experiment_result(
    result: dict[str, Any],
    output_dir: str | Path,
    logger: logging.Logger | None = None,
) -> Path:
    """Save or replace a result file for this exact experiment configuration."""
    identity = {
        "architecture": result["architecture"],
        "window": result["window"],
        "model_config": result["model_config"],
        "seed": result["seed"],
        "search_stage": result.get("search_stage", "single"),
        "train_source_fingerprint": result.get("train_source_fingerprint"),
        "validation_source_fingerprint": result.get("validation_source_fingerprint"),
    }
    config_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"rnn-{config_hash}.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if logger is not None:
        logger.info("Saved experiment record: %s", result_path)
    return result_path


def save_experiment(
    model: BixiRNN,
    result: dict[str, Any],
    output_dir: str | Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Save a model checkpoint and matching JSON result record."""
    identity = {
        "architecture": result["architecture"],
        "window": result["window"],
        "model_config": result["model_config"],
        "seed": result["seed"],
        "search_stage": result.get("search_stage", "single"),
        "train_source_fingerprint": result.get("train_source_fingerprint"),
        "validation_source_fingerprint": result.get("validation_source_fingerprint"),
    }
    config_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"rnn-{config_hash}.pt"
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, checkpoint_path)
    result["checkpoint"] = str(checkpoint_path)
    result["result_file"] = str(save_experiment_result(result, output_dir, logger=logger))
    if logger is not None:
        logger.info("Saved model checkpoint: %s", checkpoint_path)
    return result


def load_experiment_results(output_dir: str | Path) -> list[dict[str, Any]]:
    """Load saved results in ranked validation-MAE order."""
    output_dir = Path(output_dir)
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(output_dir.glob("rnn-*.json"))
    ] if output_dir.exists() else []
    # Keep the latest record for each tested configuration and source data.
    latest: dict[str, dict[str, Any]] = {}
    for result in results:
        key = json.dumps(
            {
                "architecture": result["architecture"],
                "window": result["window"],
                "model_config": result["model_config"],
                "seed": result["seed"],
                "search_stage": result.get("search_stage", "single"),
                "train_source_fingerprint": result.get("train_source_fingerprint"),
                "validation_source_fingerprint": result.get("validation_source_fingerprint"),
            },
            sort_keys=True,
        )
        latest[key] = result
    return sorted(latest.values(), key=lambda result: result["best_validation_mae"])


def comparison_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten RNN validation metrics and one persistence reference into rows."""
    rows = []
    ranked_results = sorted(results, key=lambda item: item["best_validation_mae"])
    for result in ranked_results:
        metrics = result["validation_metrics"]
        for index, target in enumerate(("arrivees_suivante", "departs_suivante")):
            rows.append(
                {
                    "Model": "RNN",
                    "Window": result["window"],
                    "Layers": result["model_config"]["num_layers"],
                    "Hidden": result["model_config"]["hidden_size"],
                    "Dropout": result["model_config"]["dropout"],
                    "Learning rate": result["model_config"]["learning_rate"],
                    "Epochs": result["model_config"]["epochs"],
                    "Search stage": result.get("search_stage", "single"),
                    "Seed": result["seed"],
                    "Best epoch": result["best_epoch"],
                    "Target": target,
                    "Validation MAE": metrics["MAE"][index],
                    "Validation RMSE": metrics["RMSE"][index],
                    "Exact (%)": metrics["Exact (%)"][index],
                    "Raw within ±1 (%)": metrics["Within ±1 (%)"][index],
                    "Rounded within ±1 (%)": metrics["Rounded within ±1 (%)"][index],
                    "Zero-target MAE": metrics["Zero-target MAE"][index],
                    "Nonzero-target MAE": metrics["Nonzero-target MAE"][index],
                    "Training seconds": result["training_seconds"],
                }
            )

    # Repeat-last-hour is independent of the input window. Report it once.
    if ranked_results:
        result = ranked_results[0]
        metrics = result["persistence_validation_metrics"]
        for index, target in enumerate(("arrivees_suivante", "departs_suivante")):
            rows.append(
                {
                    "Model": "Repeat last hour",
                    "Window": "reference",
                    "Layers": None,
                    "Hidden": None,
                    "Dropout": None,
                    "Learning rate": None,
                    "Epochs": None,
                    "Search stage": "baseline",
                    "Seed": result["seed"],
                    "Best epoch": None,
                    "Target": target,
                    "Validation MAE": metrics["MAE"][index],
                    "Validation RMSE": metrics["RMSE"][index],
                    "Exact (%)": metrics["Exact (%)"][index],
                    "Raw within ±1 (%)": metrics["Within ±1 (%)"][index],
                    "Rounded within ±1 (%)": metrics["Rounded within ±1 (%)"][index],
                    "Zero-target MAE": metrics["Zero-target MAE"][index],
                    "Nonzero-target MAE": metrics["Nonzero-target MAE"][index],
                    "Training seconds": None,
                }
            )
    return rows


def _run_candidate(
    train_data: SplitData,
    val_data: SplitData,
    *,
    window: int,
    config: RNNConfig,
    seed: int,
    device: torch.device | str | None,
    verbose: bool,
    stage: str,
    candidate_label: str,
    output_dir: str | Path,
    logger: logging.Logger | None,
) -> tuple[BixiRNN, dict[str, Any]]:
    model, result = run_rnn_experiment(
        train_data,
        val_data,
        window=window,
        config=config,
        seed=seed,
        device=device,
        verbose=verbose,
        logger=logger,
        candidate_label=candidate_label,
    )
    result["search_stage"] = stage
    save_experiment(model, result, output_dir, logger=logger)
    if logger is not None:
        logger.info(
            "%s saved: validation MAE=%.4f; JSON=%s; checkpoint=%s",
            candidate_label,
            result["best_validation_mae"],
            result["result_file"],
            result["checkpoint"],
        )
    return model, result


def run_staged_search(
    train_data: SplitData,
    val_data: SplitData,
    *,
    output_dir: str | Path,
    base_config: RNNConfig = RNNConfig(),
    seed: int = 42,
    device: torch.device | str | None = None,
    verbose: bool = False,
    windows: tuple[int, ...] = (6, 12, 24),
    hidden_sizes: tuple[int, ...] = (16, 32, 64),
    layer_counts: tuple[int, ...] = (1, 2),
    learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
    logger: logging.Logger | None = None,
) -> tuple[BixiRNN, list[dict[str, Any]]]:
    """Run staged window, layer/width, then learning-rate RNN comparisons.

    Every candidate uses the same split rows, epoch budget, batch size, and seed.
    The checkpoint for each candidate is selected by mean validation count MAE.
    """
    if train_data.feature_names != val_data.feature_names or train_data.window != val_data.window:
        raise ValueError("Train and validation sequence schemas do not match.")
    if len(train_data.X) == 0 or len(val_data.X) == 0:
        raise ValueError("Train and validation splits must contain samples.")
    if (
        train_data.source_fingerprint is not None
        and train_data.source_fingerprint == val_data.source_fingerprint
    ):
        raise ValueError("Train and validation must use different split data.")
    if not windows or any(window < 1 or window > train_data.window for window in windows):
        raise ValueError(f"Every candidate window must be between 1 and {train_data.window}.")
    if not hidden_sizes or any(size < 1 for size in hidden_sizes):
        raise ValueError("hidden_sizes must contain positive values.")
    if not layer_counts or any(layers < 1 for layers in layer_counts):
        raise ValueError("layer_counts must contain positive values.")
    if not learning_rates or any(rate <= 0 for rate in learning_rates):
        raise ValueError("learning_rates must contain positive values.")

    results: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    def record_candidate(model: BixiRNN, result: dict[str, Any]) -> None:
        nonlocal best_result, best_state
        results.append(result)
        if best_result is None or result["best_validation_mae"] < best_result["best_validation_mae"]:
            best_result = result
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    # Stage 1: isolate input-window effect at the current model settings.
    if logger is not None:
        logger.info("Search started: three staged vanilla-RNN comparisons; output=%s", output_dir)
        logger.info("Stage 1/3 started: compare input windows %s", windows)
    for candidate_index, window in enumerate(windows, start=1):
        candidate_label = f"Stage 1/3 candidate {candidate_index}/{len(windows)} window={window}h"
        model, result = _run_candidate(
            train_data, val_data, window=window, config=base_config, seed=seed,
            device=device, verbose=verbose, stage="window", candidate_label=candidate_label,
            output_dir=output_dir, logger=logger,
        )
        record_candidate(model, result)
    best_window_result = min(results, key=lambda result: result["best_validation_mae"])
    best_window = int(best_window_result["window"])
    if logger is not None:
        logger.info(
            "Stage 1/3 complete: best window=%sh; mean validation MAE=%.4f",
            best_window,
            best_window_result["best_validation_mae"],
        )

    # Stage 2: vary width and recurrent depth for the best window.
    stage_two_configs = [
        RNNConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=base_config.dropout,
            batch_size=base_config.batch_size,
            learning_rate=base_config.learning_rate,
            epochs=base_config.epochs,
        )
        for hidden_size in hidden_sizes
        for num_layers in layer_counts
        if (hidden_size, num_layers)
        != (base_config.hidden_size, base_config.num_layers)
    ]
    stage_two_results = []
    if logger is not None:
        logger.info(
            "Stage 2/3 started: compare %s layer/hidden configurations at window=%sh",
            len(stage_two_configs),
            best_window,
        )
    for candidate_index, config in enumerate(stage_two_configs, start=1):
        candidate_label = (
            f"Stage 2/3 candidate {candidate_index}/{len(stage_two_configs)} "
            f"window={best_window}h layers={config.num_layers} hidden={config.hidden_size}"
        )
        model, result = _run_candidate(
            train_data, val_data, window=best_window, config=config, seed=seed,
            device=device, verbose=verbose, stage="layers_and_width", candidate_label=candidate_label,
            output_dir=output_dir, logger=logger,
        )
        record_candidate(model, result)
        stage_two_results.append(result)
    candidates = [best_window_result, *stage_two_results]
    best_architecture = min(candidates, key=lambda result: result["best_validation_mae"])
    best_architecture_config = RNNConfig(**best_architecture["model_config"])
    if logger is not None:
        logger.info(
            "Stage 2/3 complete: best layers=%s hidden=%s; mean validation MAE=%.4f",
            best_architecture_config.num_layers,
            best_architecture_config.hidden_size,
            best_architecture["best_validation_mae"],
        )

    # Stage 3: tune only the learning rate of the best window and architecture.
    if logger is not None:
        logger.info(
            "Stage 3/3 started: compare learning rates %s at window=%sh, layers=%s, hidden=%s",
            learning_rates,
            best_architecture["window"],
            best_architecture_config.num_layers,
            best_architecture_config.hidden_size,
        )
    for candidate_index, learning_rate in enumerate(learning_rates, start=1):
        config = RNNConfig(
            hidden_size=best_architecture_config.hidden_size,
            num_layers=best_architecture_config.num_layers,
            dropout=best_architecture_config.dropout,
            batch_size=base_config.batch_size,
            learning_rate=learning_rate,
            epochs=base_config.epochs,
        )
        model, result = _run_candidate(
            train_data, val_data, window=int(best_architecture["window"]), config=config,
            seed=seed, device=device, verbose=verbose, stage="learning_rate",
            candidate_label=(
                f"Stage 3/3 candidate {candidate_index}/{len(learning_rates)} "
                f"learning_rate={learning_rate:g}"
            ),
            output_dir=output_dir, logger=logger,
        )
        record_candidate(model, result)

    # Keep only one trained model in memory; the other checkpoints are on disk.
    if best_result is None or best_state is None:
        raise RuntimeError("The staged search produced no candidate models.")
    best_config = RNNConfig(**best_result["model_config"])
    best_model = BixiRNN(len(train_data.feature_names), best_config).to(
        torch.device(best_result["device"])
    )
    best_model.load_state_dict(best_state)
    if logger is not None:
        logger.info(
            "Search complete: selected window=%sh; layers=%s; hidden=%s; learning_rate=%g; validation MAE=%.4f",
            best_result["window"],
            best_config.num_layers,
            best_config.hidden_size,
            best_config.learning_rate,
            best_result["best_validation_mae"],
        )
    return best_model, sorted(results, key=lambda result: result["best_validation_mae"])
