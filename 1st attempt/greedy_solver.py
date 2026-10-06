"""Greedy Orienteering solver."""

from __future__ import annotations

from math import dist
from typing import Mapping

from problem import Instance, load_instance, route_length, route_score


def greedy_orienteering(
    instance: Instance | Mapping[int, tuple[float, float]],
    scores: Mapping[int, float] | None = None,
    sink: int | None = None,
    source: int | None = None,
    budget: float | None = None,
) -> tuple[list[int], list[list[int]]]:
    """Construct a route by repeatedly choosing the best score/distance ratio."""
    if isinstance(instance, Instance):
        vertices, node_scores = instance.vertices, instance.scores
        sink, source, budget = instance.sink, instance.source, instance.budget
    else:
        if scores is None or sink is None or source is None or budget is None:
            raise ValueError("vertices, scores, sink, source, and budget are required")
        vertices, node_scores = instance, scores

    route = [source]
    snapshots = [route.copy()]
    unvisited = set(vertices) - {sink, source}
    current = source
    remaining = budget

    while unvisited:
        feasible = []
        for node in unvisited:
            travel = dist(vertices[current], vertices[node])
            return_cost = dist(vertices[node], vertices[sink])
            if travel + return_cost <= remaining:
                ratio = node_scores[node] / max(travel, 1e-12)
                feasible.append((ratio, node, travel))
        if not feasible:
            break
        _, node, travel = max(feasible)
        route.append(node)
        snapshots.append(route.copy())
        unvisited.remove(node)
        current = node
        remaining -= travel

    route.append(sink)
    snapshots.append(route.copy())
    return route, snapshots


def solve_file(filename: str) -> dict:
    instance = load_instance(filename)
    route, _ = greedy_orienteering(instance)
    return {
        "instance": str(filename),
        "route": route,
        "score": route_score(route, instance.scores, instance.sink, instance.source),
        "length": route_length(route, instance.vertices),
    }
