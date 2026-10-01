"""Generate Orienteering Problem instances."""

from __future__ import annotations

import math
import random
from pathlib import Path


def generate_orienteering_instance(
    filename: str | Path,
    n_nodes: int,
    map_size: float = 100,
    budget_factor: float = 1.5,
    seed: int | None = None,
    tmax: float | None = None,
) -> Path:
    """Generate an instance with source 1 and sink n_nodes.

    When ``tmax`` is supplied, it is the allowed route-length multiplier of
    the direct source-to-sink distance. Otherwise, ``budget_factor`` is used.
    """
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    if map_size <= 0 or budget_factor <= 0:
        raise ValueError("map_size and budget_factor must be positive")
    if tmax is not None and (not math.isfinite(tmax) or tmax <= 0):
        raise ValueError("tmax must be a finite positive multiplier")

    rng = random.Random(seed)
    source = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    sink = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    endpoint_distance = math.dist(sink, source)
    intermediate = [
        (rng.uniform(0, map_size), rng.uniform(0, map_size), rng.uniform(5, 15))
        for _ in range(n_nodes - 2)
    ]
    nodes = [(source[0], source[1], 0.0), *intermediate, (sink[0], sink[1], 0.0)]
    budget = (tmax if tmax is not None else budget_factor) * endpoint_distance

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{budget:.2f}\t1\n")
        for x, y, score in nodes:
            handle.write(f"{x:.3f}\t{y:.3f}\t{score:.3f}\n")
    return path


if __name__ == "__main__":
    generate_orienteering_instance(
        "example/generated_instance.txt",
        n_nodes=10,
        budget_factor=2.5,
        seed=1,
    )
