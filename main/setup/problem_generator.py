"""Generate Orienteering Problem instances."""

# Gem annoteringer som tekst, så generatorens unionstyper virker på Python 3.9.
from __future__ import annotations

import math
import random
from pathlib import Path


def generate_orienteering_instance(
    filename: str | Path,
    n_nodes: int,
    map_size: float = 100,
    seed: int | None = None,
    tmax: float | None = None,
    tmax_basis: str = "endpoint_distance",
) -> Path:
    #Generate an instance with source 1 and sink n_nodes.
    if tmax_basis not in {"endpoint_distance", "map_size"}:
        raise ValueError(
            "tmax_basis must be either 'endpoint_distance' or 'map_size'."
        )
    if map_size <= 0:
        raise ValueError("map_size must be positive.")

    rng = random.Random(seed)
    source = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    sink = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    endpoint_distance = math.dist(sink, source)
    intermediate = [
        (rng.uniform(0, map_size), rng.uniform(0, map_size), rng.uniform(5, 15))
        for _ in range(n_nodes - 2)
    ]
    nodes = [(source[0], source[1], 0.0), *intermediate, (sink[0], sink[1], 0.0)]
    ratio_base = (
        endpoint_distance if tmax_basis == "endpoint_distance" else map_size
    )
    budget = tmax * ratio_base

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{budget:.2f}\t1\n")
        for x, y, score in nodes:
            handle.write(f"{x:.3f}\t{y:.3f}\t{score:.3f}\n")
    return path
