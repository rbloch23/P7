"""Indlæs eksisterende scenarier og vælg en konfigureret trænings-/testopdeling."""

from __future__ import annotations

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
    """Afgræns scenarier efter alle, de første N eller eksplicitte instansnavne."""
    # Konfigurationen vælger listen før løsere og træningsdatasæt afvikles.
    mode = selection["mode"]
    if mode == "first_n":
        return scenarios[: selection["count"]]
    if mode == "ids":
        selected_ids = set(selection["instance_ids"])
        return [scenario for scenario in scenarios if scenario[0] in selected_ids]
    return scenarios
