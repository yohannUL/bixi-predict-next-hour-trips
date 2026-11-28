#!/usr/bin/env python3
"""Count-unit metrics for the BIXI RNN and persistence baseline."""

import numpy as np


def count_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, np.ndarray | float]:
    """Return per-target errors and exact-match scores for two count targets.

    ``Exact (%)`` evaluates each target separately after rounding predictions.
    ``Joint exact (%)`` is the sample percentage where both rounded targets
    match at the same time.
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    if actual.ndim != 2 or predicted.ndim != 2 or actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same (samples, targets) shape.")
    if actual.shape[0] == 0 or actual.shape[1] != 2:
        raise ValueError("Metrics need at least one sample and two count targets.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("actual and predicted values must be finite.")

    error = predicted - actual
    rounded = np.rint(predicted)
    return {
        "MAE": np.mean(np.abs(error), axis=0),
        "RMSE": np.sqrt(np.mean(error**2, axis=0)),
        "Exact (%)": np.mean(rounded == actual, axis=0) * 100,
        "Within ±1 (%)": np.mean(np.abs(error) <= 1, axis=0) * 100,
        "Rounded within ±1 (%)": np.mean(np.abs(rounded - actual) <= 1, axis=0) * 100,
        "Joint exact (%)": float(np.mean(np.all(rounded == actual, axis=1)) * 100),
        "Zero-target MAE": _subset_mae(actual, predicted, actual == 0),
        "Nonzero-target MAE": _subset_mae(actual, predicted, actual > 0),
    }


def _subset_mae(actual: np.ndarray, predicted: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return per-target MAE for zero/nonzero targets, or NaN when absent."""
    values = []
    for target in range(actual.shape[1]):
        selected = mask[:, target]
        values.append(float(np.mean(np.abs(predicted[selected, target] - actual[selected, target])))
                      if np.any(selected) else float("nan"))
    return np.asarray(values)
