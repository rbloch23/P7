"""Opret trænings- og testsituationer med projektets eksisterende generator."""

from __future__ import annotations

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
) -> list[Path]:
    """Generér hver instans med et reproducerbart frø og forholdsmæssigt budget."""
    # Opretter destinationsmappen før generatoren skriver sine instansfiler.
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    # Et særskilt frø pr. nummer giver forskellige, men reproducerbare instanser.
    return [
        generate_orienteering_instance(
            destination / f"{prefix}_{number:04d}.txt",
            n_nodes=node_count,
            map_size=map_size,
            seed=seed + number,
            tmax=tmax_ratio,
        )
        for number in range(1, count + 1)
    ]
