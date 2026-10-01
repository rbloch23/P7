"""Plot instances and solver routes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from problem import Instance, load_instance, route_length, route_score


def _draw_nodes(
    instance: Instance,
    ax: Axes,
    faded_nodes: set[int] | None = None,
) -> None:
    faded = faded_nodes or set()
    max_score = max(instance.scores.values(), default=1.0)
    for node, (x, y) in instance.vertices.items():
        color = (
            "orange" if node == instance.sink
            else "green" if node == instance.source
            else "skyblue"
        )
        size = (
            260
            if node in {instance.sink, instance.source}
            else 100 + 600 * instance.scores[node] / max_score
        )
        opacity = 0.2 if node in faded else 1.0
        ax.scatter(
            x,
            y,
            c=color,
            s=size,
            edgecolors="black",
            alpha=opacity,
            zorder=3,
        )
        ax.text(
            x,
            y,
            str(node),
            ha="center",
            va="center",
            fontsize=8,
            alpha=opacity,
            zorder=4,
        )


def _draw_route(instance: Instance, ax: Axes, route: list[int]) -> None:
    for a, b in zip(route, route[1:]):
        ax.annotate(
            "",
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2},
        )


def plot_instance(instance: Instance, save_path: str | Path, route: list[int] | None = None,
                  title: str | None = None,
                  faded_nodes: set[int] | None = None) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_nodes(instance, ax, faded_nodes)
    if route and len(route) > 1:
        _draw_route(instance, ax, route)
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


def plot_subtour(
    instance: Instance,
    save_path: str | Path,
    source_sink_route: list[int],
    cycle: list[int],
    title: str = "Subtour",
) -> Path:
    """Plot a connected source-sink route and a separate closed cycle."""
    total_length = route_length(source_sink_route, instance.vertices)
    total_length += route_length(cycle, instance.vertices)
    if total_length > instance.budget:
        raise ValueError(
            f"Subtour drawing exceeds budget: {total_length:.2f} > "
            f"{instance.budget:.2f}"
        )

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_nodes(instance, ax)
    for a, b in zip(source_sink_route, source_sink_route[1:]):
        ax.annotate(
            "",
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2},
        )
    for a, b in zip(cycle, cycle[1:]):
        ax.annotate(
            "",
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={"arrowstyle": "->", "color": "purple", "lw": 2},
        )

    cycle_nodes = set(cycle) - {instance.sink, instance.source}
    score = sum(instance.scores[node] for node in cycle_nodes)
    ax.set_title(
        f"{title}\n"
        f"Score: {score:.2f}  Distance: {total_length:.2f}  "
        f"Budget: {instance.budget:.2f}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_all_solutions(filename: str | Path, output_dir: str | Path,
                       solutions: Iterable[tuple[str, list[int]]],
                       titles: dict[str, str] | None = None,
                       faded_nodes_by_solution: dict[str, set[int]] | None = None
                       ) -> list[Path]:
    instance = load_instance(filename)
    output = Path(output_dir)
    titles = titles or {}
    faded_nodes_by_solution = faded_nodes_by_solution or {}
    paths = [plot_instance(instance, output / "instance.png", title="Instance")]
    for name, route in solutions:
        paths.append(
            plot_instance(
                instance,
                output / f"{name}.png",
                route,
                titles.get(name, name.upper()),
                faded_nodes_by_solution.get(name),
            )
        )
    return paths


def plot_grasp_iterations(
    filename: str | Path,
    routes: Iterable[list[int]],
    output_dir: str | Path,
    iteration_indices: Iterable[int] | None = None,
    iterations: int | None = None,
    alpha: float | None = None,
    seed: int | None = None,
    best_route: list[int] | None = None,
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
    _draw_nodes(instance, ax)

    reds = plt.get_cmap("Reds")
    denominator = max(1, len(selected) - 1)
    routes_to_plot = [all_routes[iteration] for iteration in selected]
    if best_route is not None:
        routes_to_plot[-1] = best_route

    for position, route in enumerate(routes_to_plot):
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

    final_route = routes_to_plot[-1]
    final_score = route_score(
        final_route, instance.scores, instance.sink, instance.source
    )
    final_length = route_length(final_route, instance.vertices)
    ax.set_title(
        f"GRASP iteration overlay ({len(selected)} steps)\n"
        f"Final score: {final_score:.2f}  Final length: {final_length:.2f}  "
        f"Budget: {instance.budget:.2f}"
        + (
            f"  Iterations: {iterations}  Alpha: {alpha:.2f}  Seed: {seed}"
            if iterations is not None and alpha is not None
            else ""
        )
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


def plot_route_steps(
    filename: str | Path,
    routes: Iterable[list[int]],
    output: str | Path,
    title: str,
    step_label: str = "Step",
    columns: int = 4,
    show_budget_per_step: bool = False,
    figure_metadata: str | None = None,
) -> Path:
    """Plot every route step in a grid with a fixed number of columns."""
    if columns < 1:
        raise ValueError("columns must be positive")
    instance = load_instance(filename)
    steps = list(routes)
    if not steps:
        raise ValueError("routes must contain at least one step")

    rows = (len(steps) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 5 * rows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for index, route in enumerate(steps):
        ax = axes_flat[index]
        _draw_nodes(instance, ax)
        _draw_route(instance, ax, route)
        score = route_score(route, instance.scores, instance.sink, instance.source)
        length = route_length(route, instance.vertices)
        step_title = (
            f"{step_label} {index + 1}\n"
            f"Score: {score:.2f}  Length: {length:.2f}"
        )
        if show_budget_per_step:
            step_title += f"\nBudget: {instance.budget:.2f}"
        ax.set_title(step_title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True)
        ax.axis("equal")

    for ax in axes_flat[len(steps):]:
        ax.axis("off")

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure_title = f"{title}\nBudget: {instance.budget:.2f}"
    if figure_metadata:
        figure_title += f"  {figure_metadata}"
    fig.suptitle(figure_title, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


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
