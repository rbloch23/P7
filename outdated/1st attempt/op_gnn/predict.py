"""Inference for trained Orienteering GAT checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from op_gnn.data import build_graph
from op_gnn.model import ModelConfig, OrienteeringGAT
from problem import Instance


@dataclass(frozen=True)
class PredictionResult:
    """Probabilities by original node ID and their descending ranking."""

    probabilities: dict[int, float]
    ranked_nodes: list[tuple[int, float]]


class OrienteeringPredictor:
    """Load one checkpoint once and reuse it across many instances."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device_name: str = "cpu",
    ) -> None:
        self.device = torch.device(device_name)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model = OrienteeringGAT(ModelConfig(**checkpoint["model_config"]))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict(self, instance: Instance) -> PredictionResult:
        """Predict node inclusion probabilities for one instance."""
        graph = build_graph(instance).to(str(self.device))
        with torch.no_grad():
            probabilities_tensor = self.model.probabilities(graph).cpu().tolist()
        probabilities = {
            int(node_id): float(probability)
            for node_id, probability in zip(
                graph.node_ids.cpu().tolist(), probabilities_tensor
            )
        }
        ranking = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
        return PredictionResult(probabilities, ranking)


def predict_instance(
    instance: Instance,
    checkpoint_path: str | Path,
    device_name: str = "cpu",
) -> PredictionResult:
    """Predict node-inclusion probabilities for a new instance."""
    return OrienteeringPredictor(checkpoint_path, device_name).predict(instance)
