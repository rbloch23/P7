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
    tmax_basis: str = "endpoint_distance",
    map_size: float = 100.0,
) -> list[tuple[str, Instance]]:
    """Vælg alle scenarier eller filtrér efter nodeantal og tmax-forhold."""
    # Konfigurationen vælger listen før løsere og træningsdatasæt afvikles.
    mode = selection["mode"]
    if mode not in {"all", "criteria"}:
        raise ValueError(f"Ukendt scenarieudvalgstilstand: {mode}")
    if tmax_basis not in {"endpoint_distance", "map_size"}:
        raise ValueError(
            "tmax_basis must be either 'endpoint_distance' or 'map_size'."
        )
    if map_size <= 0:
        raise ValueError("map_size must be positive.")

    selected_basis = selection.get("tmax_basis")
    if selected_basis not in {None, "endpoint_distance", "map_size"}:
        raise ValueError(
            "selection.tmax_basis must be 'endpoint_distance', 'map_size', "
            "or null."
        )
    instance_ids = set(selection.get("instance_ids", []))
    selected = []
    for scenario in scenarios:
        scenario_basis = _scenario_tmax_basis(scenario[0], tmax_basis)
        if selected_basis is not None and scenario_basis != selected_basis:
            continue
        selected.append(scenario)

    if mode == "all":
        return [
            scenario
            for scenario in selected
            if not instance_ids or scenario[0] in instance_ids
        ]

    node_counts = set(selection.get("node_counts", []))
    tmax_ratios = selection.get("tmax_ratios", [])
    if (
        mode == "criteria"
        and not instance_ids
        and not node_counts
        and not tmax_ratios
        and selected_basis is None
    ):
        raise ValueError(
            "criteria-udvalg kræver mindst ét instance_id, node_count eller "
            "tmax_ratio eller tmax_basis."
        )

    filtered = []
    for scenario in selected:
        if instance_ids and scenario[0] not in instance_ids:
            continue
        instance = scenario[1]
        if node_counts and len(instance.vertices) not in node_counts:
            continue
        if tmax_ratios:
            scenario_basis = _scenario_tmax_basis(scenario[0], tmax_basis)
            ratio_base = (
                math.dist(
                    instance.vertices[instance.source],
                    instance.vertices[instance.sink],
                )
                if scenario_basis == "endpoint_distance"
                else map_size
            )
            if not any(
                math.isclose(
                    instance.budget,
                    ratio * ratio_base,
                    rel_tol=0.0,
                    abs_tol=0.011,
                )
                for ratio in tmax_ratios
            ):
                continue
        filtered.append(scenario)
    return filtered


def _scenario_tmax_basis(instance_id: str, default_basis: str) -> str:
    """Read the ratio basis from new filenames; fall back for older scenario IDs."""
    for basis in ("endpoint_distance", "map_size"):
        if f"_basis_{basis}_tmax_" in instance_id:
            return basis
    return default_basis
