"""Run every solver and generate plots using settings/example.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exact_solver import solve_exact
from grasp_solver import grasp_orienteering_with_history
from greedy_solver import greedy_orienteering
from plotting import (
    plot_all_solutions,
    plot_grasp_iterations,
    plot_route_steps,
    plot_subtour,
)
from problem import load_instance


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


def grasp_route_steps(route: list[int]) -> list[list[int]]:
    """Return the direct route followed by GRASP's node-insertion steps."""
    if len(route) < 2:
        raise ValueError("A GRASP route must contain a source and sink")
    return [[route[0], route[-1]]] + [
        route[:index] + [route[-1]] for index in range(2, len(route))
    ]


def main() -> list[Path]:
    settings = json.loads(
        (ROOT / "settings" / "example.json").read_text(encoding="utf-8")
    )
    instance_path = ROOT / settings["instance"]
    output_dir = ROOT / settings["output_dir"]
    iterations = int(settings["grasp_iterations"])
    alpha = float(settings["grasp_alpha"])
    seed = int(settings["seed"])
    overlay_count = min(int(settings["overlay_count"]), iterations)

    instance = load_instance(instance_path)
    greedy_route, greedy_history = greedy_orienteering(instance)
    grasp_route, _, grasp_history = grasp_orienteering_with_history(
        instance, iterations=iterations, alpha=alpha, seed=seed
    )
    exact_route = solve_exact(instance)["route"]
    solutions = [
        ("greedy", greedy_route),
        ("grasp", grasp_route),
        ("exact", exact_route),
    ]
    plots = plot_all_solutions(
        instance_path,
        output_dir,
        solutions,
        titles={"grasp": f"GRASP\nIterations: {iterations}  Alpha: {alpha:.2f}"},
    )
    plots.extend(
        [
            plot_route_steps(
                instance_path,
                greedy_history,
                output_dir / "greedy_steps.png",
                "Greedy route construction",
                step_label="Greedy step",
                columns=4,
            ),
            plot_route_steps(
                instance_path,
                grasp_route_steps(grasp_route),
                output_dir / "grasp_steps.png",
                "Best GRASP route construction",
                step_label="GRASP insertion step",
                columns=4,
                figure_metadata=f"Iterations: {iterations}  Alpha: {alpha:.2f}",
            ),
            plot_subtour(
                instance,
                output_dir / "subtour.png",
                [instance.source, instance.sink],
                [4, 8, 3, 4],
                "Subtour Example",
            ),
        ]
    )
    plots.extend(
        plot_grasp_iterations(
            instance_path,
            grasp_history,
            output_dir,
            iteration_indices=evenly_spaced_indices(iterations, overlay_count),
            iterations=iterations,
            alpha=alpha,
            seed=seed,
            best_route=grasp_route,
        )
    )
    for plot in plots:
        print(f"Saved {plot}")
    return plots


if __name__ == "__main__":
    main()
