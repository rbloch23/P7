"""En kompakt Graph Attention Network-model uden afhængighed af PyG."""

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


class GraphAttentionNetwork(nn.Module):
    """Beregn node-relevans ved at vægte hver nodes nabolag med opmærksomhed."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout skal være mindst 0 og mindre end 1.")
        if negative_slope < 0.0:
            raise ValueError("negative_slope skal være ikke-negativ.")
        self.dropout = dropout
        self.negative_slope = negative_slope
        # Lineær projektion giver hver node en lært skjult repræsentation.
        self.node_projection = nn.Linear(input_channels, hidden_channels, bias=False)
        # To lærede vektorer danner opmærksomhedsscoren for henholdsvis afsender
        # og modtager i hver rettet kant.
        self.attention_source = nn.Parameter(torch.empty(hidden_channels))
        self.attention_target = nn.Parameter(torch.empty(hidden_channels))
        # Ét outputlogit pr. node kan efter sigmoid tolkes som relevanssandsynlighed.
        self.output_projection = nn.Linear(hidden_channels, 1)
        nn.init.xavier_uniform_(self.attention_source.unsqueeze(0))
        nn.init.xavier_uniform_(self.attention_target.unsqueeze(0))

    def forward(self, features: Tensor, edge_index: Tensor) -> Tensor:
        """Aggreger naborepræsentationer med maskerede, normaliserede kantvægte."""
        # Beregn lærede nodevektorer og en skalar opmærksomhedsscore for hvert nodepar.
        features = functional.dropout(
            features,
            p=self.dropout,
            training=self.training,
        )
        projected = self.node_projection(features)
        source_attention = projected @ self.attention_source
        target_attention = projected @ self.attention_target
        logits = functional.leaky_relu(
            source_attention[:, None] + target_attention[None, :],
            negative_slope=self.negative_slope,
        )
        # Kantindekset omsættes til en maske, så ikke-eksisterende kanter ignoreres.
        adjacency = torch.zeros(
            (features.shape[0], features.shape[0]),
            dtype=torch.bool,
            device=features.device,
        )
        adjacency[edge_index[0], edge_index[1]] = True
        logits = logits.masked_fill(~adjacency, -1.0e9)
        # Softmax vægter naboernes bidrag, som aggregeres før binær klassifikation.
        weights = functional.dropout(
            torch.softmax(logits, dim=1),
            p=self.dropout,
            training=self.training,
        )
        aggregated = functional.elu(weights @ projected)
        return self.output_projection(aggregated).squeeze(-1)
