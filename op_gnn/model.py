"""Graph Attention Network for per-node Orienteering probabilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv
from torch_geometric.data import Data

from op_gnn.data import EDGE_FEATURE_NAMES, GLOBAL_FEATURE_NAMES, NODE_FEATURE_NAMES


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings for the edge-aware GAT."""

    hidden_channels: int = 64
    heads: int = 4
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.hidden_channels < 1 or self.heads < 1:
            raise ValueError("hidden_channels and heads must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class OrienteeringGAT(nn.Module):
    """Predict one binary-logit score for every graph node."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        input_channels = len(NODE_FEATURE_NAMES) + len(GLOBAL_FEATURE_NAMES)
        edge_channels = len(EDGE_FEATURE_NAMES)
        self.conv1 = GATConv(
            input_channels,
            self.config.hidden_channels,
            heads=self.config.heads,
            concat=True,
            dropout=self.config.dropout,
            edge_dim=edge_channels,
        )
        self.conv2 = GATConv(
            self.config.hidden_channels * self.config.heads,
            self.config.hidden_channels,
            heads=1,
            concat=False,
            dropout=self.config.dropout,
            edge_dim=edge_channels,
        )
        self.output = nn.Linear(self.config.hidden_channels, 1)

    def forward(self, graph: Data | Batch) -> torch.Tensor:
        """Return raw per-node logits; apply sigmoid for probabilities."""
        node_features = getattr(graph, "x", None)
        global_features = getattr(graph, "global_features", None)
        edge_index = getattr(graph, "edge_index", None)
        edge_attr = getattr(graph, "edge_attr", None)
        if (
            not isinstance(node_features, torch.Tensor)
            or not isinstance(global_features, torch.Tensor)
            or not isinstance(edge_index, torch.Tensor)
            or not isinstance(edge_attr, torch.Tensor)
        ):
            raise ValueError("Graph is missing required GNN features")

        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(
                node_features.size(0),
                dtype=torch.long,
                device=node_features.device,
            )
        global_by_node = global_features[batch]
        combined_features = torch.cat((node_features, global_by_node), dim=-1)
        hidden = F.dropout(
            combined_features,
            p=self.config.dropout,
            training=self.training,
        )
        hidden = F.elu(self.conv1(hidden, edge_index, edge_attr))
        hidden = F.dropout(hidden, p=self.config.dropout, training=self.training)
        hidden = F.elu(self.conv2(hidden, edge_index, edge_attr))
        return self.output(hidden).squeeze(-1)

    def probabilities(self, graph: Data | Batch) -> torch.Tensor:
        """Return node inclusion probabilities in [0, 1]."""
        return torch.sigmoid(self(graph))

    def config_dict(self) -> dict[str, int | float]:
        """Return architecture settings suitable for checkpoint metadata."""
        return asdict(self.config)
