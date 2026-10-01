"""Shared instance representation and file I/O for the Orienteering Problem."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

Point = tuple[float, float]


@dataclass(frozen=True)
class Instance:
    vertices: dict[int, Point]
    scores: dict[int, float]
    sink: int
    source: int
    budget: float


def load_instance(filename: str | Path) -> Instance:
    """Load an instance and normalize its node IDs to 1..n.

    The first node is always the source (node 1), and the last node is always
    the sink (node n). The first line contains ``budget`` and an unused
    legacy path-count field.
    """
    path = Path(filename)
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"Instance {path} must contain a header and at least two nodes")

    budget = float(lines[0].split()[0])
    vertices: dict[int, Point] = {}
    scores: dict[int, float] = {}

    for node, line in enumerate(lines[1:], start=1):
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Invalid node line in {path}: {line!r}")
        x, y, score = map(float, fields)
        vertices[node] = (x, y)
        scores[node] = score

    return Instance(
        vertices=vertices,
        scores=scores,
        sink=len(vertices),
        source=1,
        budget=budget,
    )


def route_length(route: list[int], vertices: Mapping[int, Point]) -> float:
    """Return the Euclidean length of a route."""
    from math import dist

    return sum(dist(vertices[a], vertices[b]) for a, b in zip(route, route[1:]))


def route_score(route: list[int], scores: Mapping[int, float], sink: int, source: int) -> float:
    """Return collected reward, excluding the mandatory endpoints."""
    return sum(
        scores[node]
        for node in set(route)
        if node not in {sink, source}
    )
