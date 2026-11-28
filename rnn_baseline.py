#!/usr/bin/env python3
"""Small configurable RNN baseline for next-hour BIXI count prediction."""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn


COUNT_FEATURES = ("arrivees", "departs")
TARGET_COUNT = 2


@dataclass(frozen=True)
class RNNConfig:
    """Model and training settings that can be adjusted per experiment."""

    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    batch_size: int = 256
    learning_rate: float = 1e-3
    epochs: int = 10

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be at least 1.")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0.")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")


class BixiRNN(nn.Module):
    """Configurable vanilla RNN with one output for each next-hour count."""

    def __init__(self, input_size: int, config: RNNConfig = RNNConfig()) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be at least 1.")
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(config.hidden_size, TARGET_COUNT)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return log1p-space predictions with shape ``(batch, 2)``."""
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch, window, features).")
        if inputs.shape[1] < 1:
            raise ValueError("inputs must contain at least one time step.")
        _, hidden = self.rnn(inputs)
        return self.output(hidden[-1])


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
