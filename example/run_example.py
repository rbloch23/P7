"""Run every solver and generate example plots for the bundled instance.

Run from the repository root with:

    python example/run_example.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exact_solver import solve_exact
from grasp_solver import grasp_orienteering_with_history
from greedy_solver import greedy_orienteering
from plotting import plot_all_solutions, plot_grasp_iterations
from problem import load_instance


INSTANCE_FILE = ROOT / "testing" / "instances" / "example_instance.txt"
OUTPUT_DIR = Path(__file__).resolve().parent / "plots"
GRASP_ITERATIONS = 100
GRASP_SEED = 42


def evenly_spaced_indices(count: int, selections: int = 5) -> list[int]:
    """Return evenly spaced zero-based indices, including the first and last."""
    if count < 1:
        raise ValueError("count must be positive")
    if selections < 1 or selections > count:
        raise ValueError("selections must be between 1 and count")
    if selections == 1:
        return [0]
    return [
        round(index * (count - 1) / (selections - 1))
        for index in range(selections)
    ]


def main() -> list[Path]:
    instance = load_instance(INSTANCE_FILE)
    greedy_route, _ = greedy_orienteering(instance)
    grasp_route, _, grasp_history = grasp_orienteering_with_history(
        instance,
        iterations=GRASP_ITERATIONS,
        seed=GRASP_SEED,
    )
    exact_route = solve_exact(instance)["route"]

    plots = plot_all_solutions(
        INSTANCE_FILE,
        OUTPUT_DIR,
        [
            ("greedy", greedy_route),
            ("grasp", grasp_route),
            ("exact", exact_route),
        ],
    )
    plots.extend(
        plot_grasp_iterations(
            INSTANCE_FILE,
            grasp_history,
            OUTPUT_DIR,
            iteration_indices=evenly_spaced_indices(GRASP_ITERATIONS),
        )
    )

    for plot in plots:
        print(f"Saved {plot}")
    return plots


if __name__ == "__main__":
    main()
