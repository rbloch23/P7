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
) -> Path:
    #Generate an instance with source 1 and sink n_nodes.
    rng = random.Random(seed)
    source = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    sink = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    endpoint_distance = math.dist(sink, source)
    intermediate = [
        (rng.uniform(0, map_size), rng.uniform(0, map_size), rng.uniform(5, 15))
        for _ in range(n_nodes - 2)
    ]
    nodes = [(source[0], source[1], 0.0), *intermediate, (sink[0], sink[1], 0.0)]
    budget = tmax * endpoint_distance

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{budget:.2f}\t1\n")
        for x, y, score in nodes:
            handle.write(f"{x:.3f}\t{y:.3f}\t{score:.3f}\n")
    return path
