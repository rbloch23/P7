"""Candidate-node pruning based on GNN inclusion probabilities."""

from __future__ import annotations

import math
from typing import Mapping

from problem import Instance
from op_gnn.data import _validate_instance


def prune_instance(
    instance: Instance,
    probabilities: Mapping[int, float],
    *,
    threshold: float | None = None,
    top_k_percent: float | None = None,
) -> Instance:
    """Return an instance retaining endpoints and selected candidate nodes.

    Exactly one strategy must be supplied. For top-k pruning, the percentage is
    applied only to optional (non-endpoint) nodes; endpoints are always retained.
    """
    if (threshold is None) == (top_k_percent is None):
        raise ValueError("Specify exactly one of threshold or top_k_percent")
    node_ids = _validate_instance(instance)
    if set(probabilities) != set(node_ids):
        raise ValueError("A probability in [0, 1] is required for every instance node")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities.values()):
        raise ValueError("Node probabilities must be finite values in [0, 1]")

    optional_nodes = [
        node_id for node_id in node_ids if node_id not in {instance.source, instance.sink}
    ]
    if threshold is not None:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        retained = {
            node_id for node_id in optional_nodes if probabilities[node_id] >= threshold
        }
    else:
        assert top_k_percent is not None
        if not math.isfinite(top_k_percent) or not 0 <= top_k_percent <= 100:
            raise ValueError("top_k_percent must be in [0, 100]")
        retain_count = math.ceil(len(optional_nodes) * top_k_percent / 100)
        ranked = sorted(optional_nodes, key=lambda node: (-probabilities[node], node))
        retained = set(ranked[:retain_count])

    retained.update((instance.source, instance.sink))
    return Instance(
        vertices={node: instance.vertices[node] for node in node_ids if node in retained},
        scores={node: instance.scores[node] for node in node_ids if node in retained},
        sink=instance.sink,
        source=instance.source,
        budget=instance.budget,
    )
