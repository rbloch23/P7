"""GRASP solver for the Orienteering Problem."""

from __future__ import annotations

import random
from math import dist

from problem import Instance, load_instance, route_length, route_score


def _validate_parameters(iterations: int, alpha: float) -> None:
    if iterations < 1 or not 0 < alpha <= 1:
        raise ValueError("iterations must be positive and alpha must be in (0, 1]")


def _construct(instance: Instance, alpha: float, rng: random.Random) -> list[int]:
    route = [instance.source]
    candidates = set(instance.vertices) - {instance.sink, instance.source}
    while candidates:
        feasible = []
        current = route[-1]
        for node in candidates:
            extra = dist(instance.vertices[current], instance.vertices[node])
            if route_length(route + [node, instance.sink], instance.vertices) <= instance.budget:
                feasible.append((instance.scores[node] / max(extra, 1e-12), node))
        if not feasible:
            break
        feasible.sort(reverse=True)
        cutoff = max(1, int(alpha * len(feasible)))
        node = rng.choice(feasible[:cutoff])[1]
        route.append(node)
        candidates.remove(node)
    return route + [instance.sink]


def _local_search(route: list[int], instance: Instance) -> list[int]:
    improved = True
    while improved:
        improved = False
        visited = set(route)
        for node in set(instance.vertices) - {instance.sink, instance.source} - visited:
            for position in range(1, len(route)):
                candidate = route[:position] + [node] + route[position:]
                if (
                    route_length(candidate, instance.vertices) <= instance.budget
                    and route_score(candidate, instance.scores, instance.sink, instance.source)
                    > route_score(route, instance.scores, instance.sink, instance.source)
                ):
                    route = candidate
                    improved = True
                    break
            if improved:
                break
    return route


def grasp_orienteering(
    instance: Instance,
    iterations: int = 100,
    alpha: float = 0.3,
    seed: int | None = None,
) -> tuple[list[int], float]:
    _validate_parameters(iterations, alpha)
    rng = random.Random(seed)
    best = [instance.source, instance.sink]
    best_score = 0.0
    for _ in range(iterations):
        route = _local_search(_construct(instance, alpha, rng), instance)
        score = route_score(route, instance.scores, instance.sink, instance.source)
        if score > best_score:
            best, best_score = route, score
    return best, best_score


def grasp_orienteering_with_history(
    instance: Instance,
    iterations: int = 100,
    alpha: float = 0.3,
    seed: int | None = None,
) -> tuple[list[int], float, list[list[int]]]:
    """Run GRASP and return the best route plus one route per iteration.

    The history contains the locally improved route produced by each iteration,
    in execution order. It is suitable for convergence and route-by-route plots.
    """
    _validate_parameters(iterations, alpha)
    rng = random.Random(seed)
    best = [instance.source, instance.sink]
    best_score = 0.0
    history: list[list[int]] = []

    for _ in range(iterations):
        route = _local_search(_construct(instance, alpha, rng), instance)
        score = route_score(route, instance.scores, instance.sink, instance.source)
        history.append(route.copy())
        if score > best_score:
            best, best_score = route, score

    return best, best_score, history


def solve_file(filename: str, iterations: int = 100, seed: int | None = None) -> dict:
    instance = load_instance(filename)
    route, score = grasp_orienteering(instance, iterations=iterations, seed=seed)
    return {"instance": str(filename), "route": route, "score": score,
            "length": route_length(route, instance.vertices)}
