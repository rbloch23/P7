"""Tegn valgte løsninger gennem projektets eksisterende plotfunktion."""

from __future__ import annotations

from pathlib import Path

from main.setup.load_instance import Instance
from main.setup.plotting import plot_instance


def plot_solutions(
    instance_id: str,
    instance: Instance,
    results: dict,
    output_directory: str | Path,
) -> list[Path]:
    """Gem instans-, Exact-, GRASP- og GAT+Exact-figurer for én valgt situation."""
    # Hver scenariefigur får sin egen mappe, så billeder fra metoder ikke overskriver.
    destination = Path(output_directory) / instance_id
    destination.mkdir(parents=True, exist_ok=True)
    plot_paths = [
        plot_instance(
            instance,
            destination / "instance.png",
            title=f"Scenarie {instance_id}",
        )
    ]
    # De oprindelige plotfunktioner får alle ruter på samme fulde instans.
    for method, title in (
        ("exact", "Exact Solver"),
        ("grasp", "GRASP Solver"),
        ("gat_exact", "GAT + Exact Solver"),
    ):
        if method in results:
            plot_paths.append(
                plot_instance(
                    instance,
                    destination / f"{method}.png",
                    route=results[method]["route"],
                    title=title,
                    faded_nodes=set(results[method].get("removed_nodes", [])),
                )
            )
    return plot_paths
