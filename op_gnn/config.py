"""JSON configuration for reproducible GNN training."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from op_gnn.model import ModelConfig


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and graph split proportions."""

    seed: int = 42
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    epochs: int = 200
    patience: int = 20
    min_delta: float = 0.0001
    probability_threshold: float = 0.5
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        fractions = (
            self.train_fraction,
            self.validation_fraction,
            self.test_fraction,
        )
        if any(value <= 0 or value >= 1 for value in fractions):
            raise ValueError("Each split fraction must be between 0 and 1")
        if abs(sum(fractions) - 1.0) > 1e-8:
            raise ValueError("Train, validation, and test fractions must sum to 1")
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, epochs, and patience must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("Invalid optimizer or early-stopping value")
        if not 0 <= self.probability_threshold <= 1:
            raise ValueError("probability_threshold must be in [0, 1]")

    @classmethod
    def from_json(cls, path: str | Path) -> TrainConfig:
        """Load a standalone training config or the training section of settings."""
        settings: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(settings.get("training", settings))

    @classmethod
    def from_dict(cls, settings: dict[str, Any]) -> TrainConfig:
        """Build training settings from a mapping."""
        settings = dict(settings)
        model_settings = settings.pop("model", {})
        if not isinstance(model_settings, dict):
            raise ValueError("The 'model' config entry must be an object")
        return cls(**settings, model=ModelConfig(**model_settings))
