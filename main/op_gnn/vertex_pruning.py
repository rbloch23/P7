"""Brug GAT-forudsigelser til at danne en mindre instans før Exact Solver."""

import torch

from main.op_gnn.dataset_creation import FEATURE_NAMES, graph_representation
from main.op_gnn.gat_model import GraphAttentionNetwork
from main.setup.load_instance import Instance


def predict_relevance(
    instance: Instance,
    model_path: str,
    hidden_channels: int,
    map_size: float,
) -> dict[int, float]:
    """Indlæs modellen og beregn sandsynligheden for, at hver knude er relevant."""
    # Brug præcis de samme nodeegenskaber og kanter som under træningen.
    graph = graph_representation(instance, [], map_size=map_size)
    model = GraphAttentionNetwork(len(FEATURE_NAMES), hidden_channels)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    features = torch.tensor(graph["features"], dtype=torch.float32)
    edge_index = torch.tensor(graph["edges"], dtype=torch.long).t().contiguous()
    # Inference ændrer ikke vægtene og kræver derfor hverken gradienter eller optimizer.
    with torch.no_grad():
        probabilities = torch.sigmoid(model(features, edge_index))
    return {
        node: float(probabilities[index].item())
        for index, node in enumerate(graph["node_ids"])
    }


def prune_vertices(
    instance: Instance,
    probabilities: dict[int, float],
    relevance_threshold: float,
) -> tuple[Instance, set[int]]:
    """Behold knuder over tærsklen samt de obligatoriske kilde- og målnoder."""
    # Kilde og mål er nødvendige for en gyldig rute og bevares uanset score.
    retained_nodes = {
        node
        for node, probability in probabilities.items()
        if probability >= relevance_threshold
    }
    retained_nodes.update({instance.source, instance.sink})
    # Originale node-id'er bibeholdes, så ruten kan tegnes på den fulde instans.
    reduced_instance = Instance(
        vertices={
            node: coordinates
            for node, coordinates in instance.vertices.items()
            if node in retained_nodes
        },
        scores={
            node: score
            for node, score in instance.scores.items()
            if node in retained_nodes
        },
        sink=instance.sink,
        source=instance.source,
        budget=instance.budget,
    )
    return reduced_instance, set(instance.vertices) - retained_nodes
