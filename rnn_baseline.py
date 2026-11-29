#!/usr/bin/env python3
"""Small configurable RNN baseline for next-hour BIXI count prediction."""

from dataclasses import dataclass
from math import pi
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn


COUNT_FEATURES = ("arrivees", "departs")
TARGET_COUNT = 2
CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM}

# Variable groups for experiments: (sequence features, target-hour context features).
FEATURE_GROUPS = {
    "historique": (("arrivees", "departs"), ()),
    "calendrier": ((), ("heure_du_jour", "jour_semaine", "ferie")),
    "meteo_cible": ((), ("temp_cible", "pluie_mm_cible", "nuages_cible", "vent_cible",
                         "humidite_cible", "meteo_cible_manquante")),
    "meteo_decalee": (("pluie", "soleil", "chaud", "meteo_manquante"), ()),
    "travaux": (("travaux",), ("travaux_500m",)),
    "travaux_fenetre": (("travaux",), ()),  # 2 km flag in the window only, as in the first model
    "metro": ((), ("panne_metro_500m",)),
}
_BINARY_CONTEXT = {"ferie", "meteo_cible_manquante", "panne_metro_500m"}
_LOG_CONTEXT = {"pluie_mm_cible", "travaux_500m"}


def select_features(
    groups: Sequence[str], feature_names: Sequence[str], context_names: Sequence[str]
) -> tuple[list[int], list[int]]:
    """Return the sequence and context column indices used by a list of variable groups."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}.")
    sequence = {name for group in groups for name in FEATURE_GROUPS[group][0]}
    context = {name for group in groups for name in FEATURE_GROUPS[group][1]}
    missing = (sequence - set(feature_names)) | (context - set(context_names))
    if missing:
        raise ValueError(f"Columns missing from the split: {sorted(missing)}.")
    return ([index for index, name in enumerate(feature_names) if name in sequence],
            [index for index, name in enumerate(context_names) if name in context])


class ContextEncoder:
    """Encode target-hour variables; statistics come from the training split only.

    Hour and weekday become sine/cosine pairs (23 h is next to 0 h), weekday also
    gives a weekend flag, rain and work counts use log1p, binary flags stay as is,
    and every other value is standardized with the training mean and deviation.
    """

    def __init__(self, context_names: Sequence[str]) -> None:
        self.context_names = tuple(context_names)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _expand(self, values: np.ndarray) -> tuple[np.ndarray, list[bool]]:
        columns, scaled = [], []
        for index, name in enumerate(self.context_names):
            value = values[:, index]
            if name == "heure_du_jour":
                angle = 2 * pi * value / 24
                columns += [np.sin(angle), np.cos(angle)]
                scaled += [False, False]
            elif name == "jour_semaine":
                angle = 2 * pi * value / 7
                columns += [np.sin(angle), np.cos(angle), (value >= 5).astype(np.float32)]
                scaled += [False, False, False]
            elif name in _BINARY_CONTEXT:
                columns.append(value)
                scaled.append(False)
            else:
                columns.append(np.log1p(value) if name in _LOG_CONTEXT else value)
                scaled.append(True)
        if not columns:
            return np.zeros((len(values), 0), dtype=np.float32), []
        return np.stack(columns, axis=1).astype(np.float32), scaled

    def fit(self, train_context: np.ndarray) -> "ContextEncoder":
        expanded, scaled = self._expand(np.asarray(train_context, dtype=np.float32))
        mask = np.asarray(scaled, dtype=bool)
        mean = expanded.mean(axis=0) if expanded.shape[1] else np.zeros(0)
        std = expanded.std(axis=0) if expanded.shape[1] else np.ones(0)
        self.mean = np.where(mask, mean, 0).astype(np.float32)
        self.std = np.where(mask & (std > 0), std, 1).astype(np.float32)
        return self

    @property
    def output_size(self) -> int:
        return len(self._expand(np.zeros((1, len(self.context_names)), dtype=np.float32))[1])

    def transform(self, context: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise ValueError("Call fit() on the training context first.")
        expanded, _ = self._expand(np.asarray(context, dtype=np.float32))
        return (expanded - self.mean) / self.std


@dataclass(frozen=True)
class RNNConfig:
    """Training settings that can be adjusted from a notebook."""

    hidden_size: int = 32
    batch_size: int = 256
    learning_rate: float = 1e-3
    epochs: int = 10
    cell: str = "rnn"  # "rnn" (vanilla) or "lstm"
    head_hidden: int = 0  # 0: linear output layer; > 0: one hidden ReLU layer of this size

    def __post_init__(self) -> None:
        if self.cell not in CELLS:
            raise ValueError(f"cell must be one of {tuple(CELLS)}.")
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be at least 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0.")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")
        if self.head_hidden < 0:
            raise ValueError("head_hidden must be nonnegative.")


class BixiRNN(nn.Module):
    """One-layer recurrent network (vanilla RNN or LSTM) with one output for each next-hour count.

    With ``context_size > 0``, the output layer also receives target-hour variables
    (calendar, weather...) next to the recurrent summary of the past window.
    """

    def __init__(self, input_size: int, config: RNNConfig = RNNConfig(), context_size: int = 0) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be at least 1.")
        if context_size < 0:
            raise ValueError("context_size must be nonnegative.")
        self.context_size = context_size
        self.rnn = CELLS[config.cell](
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        head_input = config.hidden_size + context_size
        if config.head_hidden:
            self.output = nn.Sequential(
                nn.Linear(head_input, config.head_hidden), nn.ReLU(),
                nn.Linear(config.head_hidden, TARGET_COUNT),
            )
        else:
            self.output = nn.Linear(head_input, TARGET_COUNT)

    def forward(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        """Return log1p-space predictions with shape ``(batch, 2)``."""
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch, window, features).")
        if inputs.shape[1] < 1:
            raise ValueError("inputs must contain at least one time step.")
        _, hidden = self.rnn(inputs)
        if isinstance(hidden, tuple):  # LSTM returns (h_n, c_n)
            hidden = hidden[0]
        summary = hidden[-1]
        if self.context_size:
            if context is None or tuple(context.shape) != (inputs.shape[0], self.context_size):
                raise ValueError(f"context must have shape (batch, {self.context_size}).")
            summary = torch.cat((summary, context), dim=1)
        elif context is not None and context.shape[-1]:
            raise ValueError("This model was built without context_size.")
        return self.output(summary)


def transform_inputs(inputs: Tensor, feature_names: Sequence[str]) -> Tensor:
    """Apply log1p to arrivals and departures; preserve binary features."""
    if inputs.ndim < 2 or inputs.shape[-1] != len(feature_names):
        raise ValueError("The final input dimension must match feature_names.")
    count_indices = [index for index, name in enumerate(feature_names) if name in COUNT_FEATURES]
    if not count_indices:
        return inputs
    if torch.any(inputs[..., count_indices] < 0):
        raise ValueError("Count input features must be nonnegative.")
    transformed = inputs.clone()
    transformed[..., count_indices] = torch.log1p(transformed[..., count_indices])
    return transformed


def transform_targets(targets: Tensor) -> Tensor:
    """Apply log1p to arrivals and departures for stable count training."""
    if targets.ndim < 1 or targets.shape[-1] != TARGET_COUNT:
        raise ValueError("Targets must have two columns: arrivals and departures.")
    if torch.any(targets < 0):
        raise ValueError("Count targets must be nonnegative.")
    return torch.log1p(targets)


def predictions_to_counts(predictions: Tensor) -> Tensor:
    """Convert log1p-space predictions to nonnegative count estimates."""
    if predictions.ndim < 1 or predictions.shape[-1] != TARGET_COUNT:
        raise ValueError("Predictions must have two columns: arrivals and departures.")
    return torch.expm1(predictions).clamp_min(0)
