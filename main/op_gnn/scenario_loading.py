"""Indlæs eksisterende scenarier og vælg en konfigureret trænings-/testopdeling."""

from __future__ import annotations

import math
import random
from pathlib import Path

from main.setup.load_instance import Instance, load_instance


def load_scenario_files(directory: str | Path) -> list[Path]:
    """Find tekstinstanserne i en mappe i stabil alfabetisk rækkefølge."""
    # Kun eksisterende instansformat (*.txt) indlæses; manifests ignoreres.
    return sorted(Path(directory).glob("*.txt"))


def split_scenario_files(
    training_directory: str | Path,
    testing_directory: str | Path,
    input_directory: str | Path,
    split_method: str,
    train_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """Brug separate mapper eller fordel én fælles mappe reproducerbart."""
    # Separate mapper bevarer brugerens eksplicitte opdeling uden at blande filer.
    if split_method == "separate_directories":
        return (
            load_scenario_files(training_directory),
            load_scenario_files(testing_directory),
        )
    # En fælles mappe blandes med et fast frø, før forholdet anvendes.
    files = load_scenario_files(input_directory)
    random.Random(seed).shuffle(files)
    split_index = int(len(files) * train_ratio)
    return files[:split_index], files[split_index:]


def load_scenarios(files: list[Path]) -> list[tuple[str, Instance]]:
    """Læs hver tekstfil gennem den eksisterende instansindlæser."""
    # Filens stamnavn bliver et stabilt identifikationsfelt i alle resultater.
    return [(path.stem, load_instance(path)) for path in files]


def select_scenarios(
    scenarios: list[tuple[str, Instance]],
    selection: dict,
) -> list[tuple[str, Instance]]:
    """Vælg alle scenarier eller filtrér efter nodeantal og tmax-forhold."""
    # Konfigurationen vælger listen før løsere og træningsdatasæt afvikles.
    mode = selection["mode"]
    if mode == "all":
        return scenarios
    if mode != "criteria":
        raise ValueError(f"Ukendt scenarieudvalgstilstand: {mode}")

    node_counts = set(selection.get("node_counts", []))
    tmax_ratios = selection.get("tmax_ratios", [])
    if not node_counts and not tmax_ratios:
        raise ValueError(
            "criteria-udvalg kræver mindst én node_count eller tmax_ratio."
        )

    selected = []
    for scenario in scenarios:
        instance = scenario[1]
        if node_counts and len(instance.vertices) not in node_counts:
            continue
        if tmax_ratios:
            endpoint_distance = math.dist(
                instance.vertices[instance.source],
                instance.vertices[instance.sink],
            )
            if not any(
                math.isclose(
                    instance.budget,
                    ratio * endpoint_distance,
                    rel_tol=0.0,
                    abs_tol=0.011,
                )
                for ratio in tmax_ratios
            ):
                continue
        selected.append(scenario)
    return selected
