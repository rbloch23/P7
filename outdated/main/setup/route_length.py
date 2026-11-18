from typing import Mapping
from math import dist # dist bruges til at beregne den euklidiske afstand mellem to punkter


def route_length(route: list[int], vertices: Mapping[int, tuple[float, float]]) -> float:
    return sum(dist(vertices[a], vertices[b]) for a, b in zip(route, route[1:]))