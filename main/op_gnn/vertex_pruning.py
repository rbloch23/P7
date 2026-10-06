"""Brug GAT-forudsigelser til at danne en mindre instans før Exact Solver."""

from math import floor

import torch

from main.op_gnn.dataset_creation import FEATURE_NAMES, graph_representation
from main.op_gnn.gat_model import GraphAttentionNetwork
from main.setup.load_instance import Instance


def predict_relevance(
    instance: Instance,
    model_path: str,
    gat_settings: dict,
    map_size: float,
) -> dict[int, float]:
    """Indlæs modellen og beregn sandsynligheden for, at hver knude er relevant."""
    # Brug præcis de samme nodeegenskaber og kanter som under træningen.
    graph = graph_representation(instance, [], map_size=map_size)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model_metadata = checkpoint["metadata"]
    model = GraphAttentionNetwork(
        len(FEATURE_NAMES),
        gat_settings["hidden_channels"],
        dropout=gat_settings["dropout"],
        negative_slope=gat_settings["negative_slope"],
    )
    model_architecture = {
        "hidden_channels": model_metadata["hidden_channels"],
        "dropout": model_metadata.get("dropout", 0.0),
        "negative_slope": model_metadata.get("negative_slope", 0.2),
    }
    configured_architecture = {
        key: gat_settings[key]
        for key in model_architecture
    }
    if model_architecture != configured_architecture:
        raise ValueError("GAT-indstillingerne passer ikke til den gemte model.")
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
    k_percentage: float,
) -> tuple[Instance, set[int]]:
    """Fjern k-procent af alle knuder med lavest sandsynlighed, bortset fra endepunkterne."""
    if not 0 <= k_percentage <= 100:
        raise ValueError("k_percentage skal være mellem 0 og 100.")
    removal_count = floor(len(instance.vertices) * k_percentage / 100)
    # Kilde og mål er nødvendige for en gyldig rute og bevares uanset score.
    removable_nodes = sorted(
        (
            node
            for node in instance.vertices
            if node not in {instance.source, instance.sink}
        ),
        key=lambda node: (probabilities[node], node),
    )
    removed_nodes = set(removable_nodes[:removal_count])
    retained_nodes = set(instance.vertices) - removed_nodes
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
    return reduced_instance, removed_nodes
