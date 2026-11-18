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
        return cls(**settings, model=ModelConfig(**model_settings))
