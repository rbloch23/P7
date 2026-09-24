"""Plot instances and solver routes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from problem import Instance, load_instance, route_length, route_score


def plot_instance(instance: Instance, save_path: str | Path, route: list[int] | None = None,
                  title: str | None = None) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    max_score = max(instance.scores.values(), default=1.0)
    for node, (x, y) in instance.vertices.items():
        endpoint = node in {instance.sink, instance.source}
        color = "orange" if node == instance.sink else "green" if node == instance.source else "skyblue"
        size = 260 if endpoint else 100 + 600 * instance.scores[node] / max_score
        ax.scatter(x, y, c=color, s=size, edgecolors="black", zorder=3)
        ax.text(x, y, str(node), ha="center", va="center", fontsize=8, zorder=4)
    if route and len(route) > 1:
        for a, b in zip(route, route[1:]):
            ax.annotate("", xy=instance.vertices[b], xytext=instance.vertices[a],
                        arrowprops={"arrowstyle": "->", "color": "red", "lw": 2})
        score = route_score(route, instance.scores, instance.sink, instance.source)
        length = route_length(route, instance.vertices)
        ax.set_title(
            f"{title or 'Solution'}\n"
            f"Score: {score:.2f}  Length: {length:.2f}  "
            f"Budget: {instance.budget:.2f}"
        )
    else:
        ax.set_title(f"{title or 'Instance'}\nBudget: {instance.budget:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_all_solutions(filename: str | Path, output_dir: str | Path,
                       solutions: Iterable[tuple[str, list[int]]]) -> list[Path]:
    instance = load_instance(filename)
    output = Path(output_dir)
    paths = [plot_instance(instance, output / "instance.png", title="Instance")]
    for name, route in solutions:
        paths.append(plot_instance(instance, output / f"{name}.png", route, name.upper()))
    return paths


def plot_from_result(filename: str | Path, route: list[int], output: str | Path,
                     title: str) -> Path:
    return plot_instance(load_instance(filename), output, route, title)


def plot_grasp_iterations(
    filename: str | Path,
    routes: Iterable[list[int]],
    output_dir: str | Path,
    iteration_indices: Iterable[int] | None = None,
) -> list[Path]:
    """Overlay selected GRASP routes in one plot.

    Earlier routes are drawn with lower opacity and the final selected route is
    drawn darkest, making progression visible without creating one file per
    iteration.
    """
    instance = load_instance(filename)
    all_routes = list(routes)
    selected = (
        list(range(len(all_routes)))
        if iteration_indices is None
        else list(iteration_indices)
    )
    for iteration in selected:
        if iteration < 0 or iteration >= len(all_routes):
            raise IndexError(f"GRASP iteration {iteration} is outside the history")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "grasp_iterations_overlay.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    max_score = max(instance.scores.values(), default=1.0)
    for node, (x, y) in instance.vertices.items():
        endpoint = node in {instance.sink, instance.source}
        color = "orange" if node == instance.sink else "green" if node == instance.source else "skyblue"
        size = 260 if endpoint else 100 + 600 * instance.scores[node] / max_score
        ax.scatter(x, y, c=color, s=size, edgecolors="black", zorder=3)
        ax.text(x, y, str(node), ha="center", va="center", fontsize=8, zorder=4)

    reds = plt.get_cmap("Reds")
    denominator = max(1, len(selected) - 1)
    for position, iteration in enumerate(selected):
        route = all_routes[iteration]
        opacity = 0.2 + 0.8 * position / denominator
        red_nuance = 0.45 + 0.5 * position / denominator
        for a, b in zip(route, route[1:]):
            ax.annotate(
                "",
                xy=instance.vertices[b],
                xytext=instance.vertices[a],
                arrowprops={
                    "arrowstyle": "->",
                    "color": reds(red_nuance),
                    "lw": 1.5 + 1.5 * position / denominator,
                    "alpha": opacity,
                },
            )

    final_route = all_routes[selected[-1]]
    final_score = route_score(
        final_route, instance.scores, instance.sink, instance.source
    )
    final_length = route_length(final_route, instance.vertices)
    ax.set_title(
        f"GRASP iteration overlay ({len(selected)} steps)\n"
        f"Final score: {final_score:.2f}  Final length: {final_length:.2f}  "
        f"Budget: {instance.budget:.2f}"
    )
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=reds(0.45 + 0.5 * position / denominator),
                alpha=0.2 + 0.8 * position / denominator,
                linewidth=1.5 + 1.5 * position / denominator,
                label=f"Iteration {iteration + 1}",
            )
            for position, iteration in enumerate(selected)
        ],
        loc="best",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [path]


def generate_all_plots(filename: str | Path, output_dir: str | Path,
                       grasp_iterations: int = 100,
                       grasp_seed: int | None = None,
                       include_exact: bool = True) -> list[Path]:
    """Run the available solvers and write instance, greedy, GRASP, and exact plots."""
    from grasp_solver import grasp_orienteering
    from greedy_solver import greedy_orienteering

    instance = load_instance(filename)
    solutions = [
        ("greedy", greedy_orienteering(instance)[0]),
        ("grasp", grasp_orienteering(
            instance, iterations=grasp_iterations, seed=grasp_seed
        )[0]),
    ]
    if include_exact:
        from exact_solver import solve_exact

        solutions.append(("exact", solve_exact(instance)["route"]))
    return plot_all_solutions(filename, output_dir, solutions)
