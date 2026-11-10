"""Brug GAT-forudsigelser til at danne en mindre instans før Exact Solver."""

from __future__ import annotations

import math
from math import floor

import torch

from main.op_gnn.dataset_creation import (
    EDGE_FEATURE_NAMES,
    FEATURE_NAMES,
    graph_representation,
)
from main.op_gnn.gat_model import GraphAttentionNetwork
from main.setup.load_instance import Instance


def load_gat_model(
    model_path: str,
    gat_settings: dict,
) -> GraphAttentionNetwork:
    """Load and validate a trained GAT model before per-instance timing starts."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model_metadata = checkpoint["metadata"]
    model = GraphAttentionNetwork(
        input_channels=len(FEATURE_NAMES),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=gat_settings["hidden_channels"],
        heads=gat_settings.get("heads", 4),
        dropout=gat_settings["dropout"],
        negative_slope=gat_settings["negative_slope"],
        max_node_count=model_metadata.get("max_node_count", 100),
    )
    model_architecture = {
        "hidden_channels": model_metadata["hidden_channels"],
        "heads": model_metadata.get("heads", 4),
        "num_layers": model_metadata.get("num_layers", 2),
        "dropout": model_metadata.get("dropout", 0.0),
        "negative_slope": model_metadata.get("negative_slope", 0.2),
    }
    configured_architecture = {
        "hidden_channels": gat_settings["hidden_channels"],
        "heads": gat_settings.get("heads", 4),
        "num_layers": gat_settings.get("num_layers", 2),
        "dropout": gat_settings["dropout"],
        "negative_slope": gat_settings["negative_slope"],
    }
    if model_architecture != configured_architecture:
        raise ValueError("GAT-indstillingerne passer ikke til den gemte model.")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_relevance(
    instance: Instance,
    model: GraphAttentionNetwork,
    map_size: float,
) -> dict[int, float]:
    """Use a preloaded model to estimate each node's relevance."""
    # Brug præcis de samme nodeegenskaber og kanter som under træningen.
    graph = graph_representation(
        instance,
        [],
        map_size=map_size,
        max_node_count=model.max_node_count,
    )
    features = torch.tensor(graph["features"], dtype=torch.float32)
    edge_index = torch.tensor(graph["edges"], dtype=torch.long).t().contiguous()
    edge_features = torch.tensor(graph["edge_features"], dtype=torch.float32)
    # Inference ændrer ikke vægtene og kræver derfor hverken gradienter eller optimizer.
    with torch.no_grad():
        probabilities = torch.sigmoid(model(features, edge_index, edge_features))
    return {
        node: float(probabilities[index].item())
        for index, node in enumerate(graph["node_ids"])
    }


def select_elbow_threshold(
    instance: Instance,
    probabilities: dict[int, float],
    weighting: dict | None = None,
) -> float:
    """Select a pruning threshold using weighted distance to the chord."""
    candidates = [
        node
        for node in instance.vertices
        if node not in {instance.source, instance.sink}
    ]
    scores = sorted({probabilities[node] for node in candidates})
    thresholds = sorted(
        {
            0.0,
            *(math.nextafter(score, 1.0) for score in scores),
            1.0,
        }
    )
    if len(thresholds) < 3:
        return 0.0

    pruned_percentages = [
        100.0
        * sum(probabilities[node] < threshold for node in candidates)
        / len(instance.vertices)
        for threshold in thresholds
    ]
    x_span = thresholds[-1] - thresholds[0]
    y_span = pruned_percentages[-1] - pruned_percentages[0]
    if x_span == 0.0:
        return 0.0

    weighting = weighting or {}
    function = weighting.get("function", "power")
    strength = (
        weighting.get("strength", 1.0)
        if weighting.get("enabled", True)
        else 0.0
    )
    exponent = (weighting or {}).get("exponent", 1.0)
    if (
        function not in {"linear", "power", "exponential"}
        or not isinstance(strength, (int, float))
        or isinstance(strength, bool)
        or not math.isfinite(strength)
        or strength < 0
        or not isinstance(exponent, (int, float))
        or isinstance(exponent, bool)
        or not math.isfinite(exponent)
        or exponent <= 0
    ):
        raise ValueError(
            "Invalid elbow weighting; use linear, power, or exponential "
            "with non-negative strength and positive exponent."
        )

    distances = []
    for threshold, percentage in zip(thresholds, pruned_percentages):
        normalized_x = (threshold - thresholds[0]) / x_span
        normalized_y = (
            0.0 if y_span == 0.0
            else (percentage - pruned_percentages[0]) / y_span
        )
        distance = abs(normalized_y - normalized_x) / math.sqrt(2.0)
        lower_fraction = 1.0 - normalized_x
        if function == "linear":
            emphasis = lower_fraction
        elif function == "power":
            emphasis = lower_fraction ** exponent
        else:
            emphasis = (
                math.exp(exponent * lower_fraction) - 1.0
            ) / (math.exp(exponent) - 1.0)
        distances.append(distance * (1.0 + strength * emphasis))

    elbow_index = max(
        range(1, len(thresholds) - 1),
        key=distances.__getitem__,
    )
    return thresholds[elbow_index]


def prune_vertices(
    instance: Instance,
    probabilities: dict[int, float],
    k_percentage: float | None = None,
    *,
    method: str = "percentage",
    importance_threshold: float | None = None,
    elbow_weighting: dict | None = None,
) -> tuple[Instance, set[int]]:
    """Prune by percentage, threshold, or weighted chord-distance elbow."""
    if method == "percentage":
        if (
            k_percentage is None
            or isinstance(k_percentage, bool)
            or not math.isfinite(k_percentage)
            or not 0 <= k_percentage <= 100
        ):
            raise ValueError("k_percentage skal være mellem 0 og 100.")
    elif method == "threshold":
        if (
            importance_threshold is None
            or isinstance(importance_threshold, bool)
            or not math.isfinite(importance_threshold)
            or not 0.0 <= importance_threshold <= 1.0
        ):
            raise ValueError(
                "importance_threshold skal være mellem 0 og 1."
            )
    elif method != "elbow":
        raise ValueError(
            "Pruning method must be 'percentage', 'threshold', or 'elbow'."
        )

    # Kilde og mål er nødvendige for en gyldig rute og bevares uanset score.
    candidates = [
        node
        for node in instance.vertices
        if node not in {instance.source, instance.sink}
    ]
    if method == "percentage":
        if k_percentage is None:
            raise RuntimeError("Percentage pruning requires k_percentage.")
        removable_nodes = sorted(
            candidates,
            key=lambda node: (probabilities[node], node),
        )
        removal_count = floor(len(instance.vertices) * k_percentage / 100)
        removed_nodes = set(removable_nodes[:removal_count])
    elif method == "threshold":
        if importance_threshold is None:
            raise RuntimeError("Threshold pruning requires importance_threshold.")
        removed_nodes = {
            node
            for node in candidates
            if probabilities[node] < importance_threshold
        }
    else:
        elbow_threshold = select_elbow_threshold(
            instance,
            probabilities,
            elbow_weighting,
        )
        removed_nodes = {
            node for node in candidates if probabilities[node] < elbow_threshold
        }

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
