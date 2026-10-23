"""En edge-aware Graph Attention Network uden afhængighed af PyG."""

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


class GraphAttentionLayer(nn.Module):
    """Et multi-head attention-lag, der også bruger kantfeatures."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        edge_channels: int,
        heads: int,
        dropout: float,
        negative_slope: float,
        concatenate_heads: bool,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.output_channels = output_channels
        self.concatenate_heads = concatenate_heads
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.node_projection = nn.Linear(
            input_channels,
            heads * output_channels,
            bias=False,
        )
        self.edge_projection = nn.Linear(
            edge_channels,
            heads * output_channels,
            bias=False,
        )
        self.attention_source = nn.Parameter(torch.empty(heads, output_channels))
        self.attention_target = nn.Parameter(torch.empty(heads, output_channels))
        self.attention_edge = nn.Parameter(torch.empty(heads, output_channels))
        self.bias = nn.Parameter(torch.zeros(heads, output_channels))
        nn.init.xavier_uniform_(self.attention_source)
        nn.init.xavier_uniform_(self.attention_target)
        nn.init.xavier_uniform_(self.attention_edge)

    def forward(
        self,
        features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        node_count = features.shape[0]
        features = functional.dropout(
            features,
            p=self.dropout,
            training=self.training,
        )
        projected = self.node_projection(features).view(
            node_count,
            self.heads,
            self.output_channels,
        )
        edge_projected = self.edge_projection(edge_features).view(
            edge_features.shape[0],
            self.heads,
            self.output_channels,
        )
        source, target = edge_index
        edge_logits = (
            (projected[source] * self.attention_source).sum(dim=-1)
            + (projected[target] * self.attention_target).sum(dim=-1)
            + (edge_projected * self.attention_edge).sum(dim=-1)
        )

        logits = features.new_full(
            (self.heads, node_count, node_count),
            -1.0e9,
        )
        logits[:, source, target] = edge_logits.transpose(0, 1)
        weights = functional.dropout(
            torch.softmax(
                functional.leaky_relu(
                    logits,
                    negative_slope=self.negative_slope,
                ),
                dim=-1,
            ),
            p=self.dropout,
            training=self.training,
        )
        aggregated = torch.bmm(weights, projected.transpose(0, 1))
        aggregated = aggregated.transpose(0, 1) + self.bias
        if self.concatenate_heads:
            return aggregated.reshape(node_count, -1)
        return aggregated.mean(dim=1)


class GraphAttentionNetwork(nn.Module):
    """Forudsig relevans for hver knude med to edge-aware attention-lag."""

    def __init__(
        self,
        input_channels: int,
        edge_channels: int,
        hidden_channels: int,
        heads: int = 4,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        max_node_count: int = 100,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout skal være mindst 0 og mindre end 1.")
        if negative_slope < 0.0:
            raise ValueError("negative_slope skal være ikke-negativ.")
        if hidden_channels <= 0 or heads <= 0:
            raise ValueError("hidden_channels og heads skal være positive.")

        self.hidden_channels = hidden_channels
        self.heads = heads
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.max_node_count = max_node_count
        self.input_channels = input_channels
        self.attention1 = GraphAttentionLayer(
            input_channels,
            hidden_channels,
            edge_channels,
            heads,
            dropout,
            negative_slope,
            concatenate_heads=True,
        )
        self.residual1 = nn.Linear(
            input_channels,
            hidden_channels * heads,
            bias=False,
        )
        self.attention2 = GraphAttentionLayer(
            hidden_channels * heads,
            hidden_channels,
            edge_channels,
            heads=1,
            dropout=dropout,
            negative_slope=negative_slope,
            concatenate_heads=False,
        )
        self.residual2 = nn.Linear(
            hidden_channels * heads,
            hidden_channels,
            bias=False,
        )
        self.output_projection = nn.Linear(
            hidden_channels + input_channels,
            1,
        )

    def forward(
        self,
        features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        """Returnér ét råt klassifikationslogit for hver knude."""
        original_features = features
        layer1_output = functional.elu(
            self.attention1(features, edge_index, edge_features)
            + self.residual1(features)
        )
        attention_input = functional.dropout(
            layer1_output,
            p=self.dropout,
            training=self.training,
        )
        hidden = functional.elu(
            self.attention2(attention_input, edge_index, edge_features)
            + self.residual2(layer1_output)
        )
        return self.output_projection(
            torch.cat((hidden, original_features), dim=-1)
        ).squeeze(-1)
