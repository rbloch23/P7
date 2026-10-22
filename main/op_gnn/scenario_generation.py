"""Opret trænings- og testsituationer med projektets eksisterende generator."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from main.setup.problem_generator import generate_orienteering_instance


def generate_scenarios(
    directory: str | Path,
    count: int,
    node_count: int,
    tmax_ratio: float,
    map_size: float,
    seed: int,
    prefix: str,
    tmax_basis: str = "endpoint_distance",
) -> list[Path]:
    """Generér hver instans med et reproducerbart frø og forholdsmæssigt budget."""
    # Opretter destinationsmappen før generatoren skriver sine instansfiler.
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    if tmax_basis not in {"endpoint_distance", "map_size"}:
        raise ValueError(
            "tmax_basis must be either 'endpoint_distance' or 'map_size'."
        )
    # Et særskilt frø pr. nummer giver forskellige, men reproducerbare instanser.
    return [
        generate_orienteering_instance(
            destination
            / (
                f"{prefix}_basis_{tmax_basis}_tmax_{tmax_ratio:g}_"
                f"{number:04d}.txt"
            ),
            n_nodes=node_count,
            map_size=map_size,
            seed=seed + number,
            tmax=tmax_ratio,
            tmax_basis=tmax_basis,
        )
        for number in range(1, count + 1)
    ]


def generate_scenario_groups(
    directory: str | Path,
    count: int,
    node_counts: list[int],
    tmax_ratios: list[float],
    map_size: float,
    seed: int,
    prefix: str,
    tmax_basis: str = "endpoint_distance",
) -> list[Path]:
    """Generér samme antal instanser for hver kombination af n og tmax."""
    if not node_counts or not tmax_ratios:
        raise ValueError("node_counts og tmax_ratios skal begge indeholde værdier.")
    if count < 0:
        raise ValueError("count skal være ikke-negativ.")
    if tmax_basis not in {"endpoint_distance", "map_size"}:
        raise ValueError(
            "tmax_basis must be either 'endpoint_distance' or 'map_size'."
        )

    generated = []
    for group_index, (node_count, tmax_ratio) in enumerate(
        product(node_counts, tmax_ratios)
    ):
        group_prefix = f"{prefix}_n{node_count}"
        generated.extend(
            generate_scenarios(
                directory=directory,
                count=count,
                node_count=node_count,
                tmax_ratio=tmax_ratio,
                map_size=map_size,
                seed=seed + group_index * 1_000_000,
                prefix=group_prefix,
                tmax_basis=tmax_basis,
            )
        )
    return generated
