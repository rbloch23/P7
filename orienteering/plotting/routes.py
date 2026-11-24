"""Instance, route and iteration-route visualization utilities."""
from __future__ import annotations
from pathlib import Path
import math
from typing import Iterable
import matplotlib.pyplot as plt
from orienteering.plotting.style import node_label_size
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from orienteering.instances.data import Instance, load_instance
from orienteering.instances.data import route_length
from orienteering.instances.data import route_score

def _draw_nodes(instance: Instance, ax: Axes, faded_nodes: set[int] | None=None, *, show_node_labels: bool=True) -> None:
    faded = faded_nodes or set()
    max_score = max(max(instance.scores.values(), default=0.0), 1e-12)
    for node, (x, y) in instance.vertices.items():
        color = 'orange' if node == instance.sink else 'green' if node == instance.source else 'skyblue'
        size = 260 if node in {instance.sink, instance.source} else 100 + 600 * instance.scores[node] / max_score
        opacity = 0.2 if node in faded else 1.0
        ax.scatter(x, y, c=color, s=size, edgecolors='black', alpha=opacity, zorder=3)
        if show_node_labels:
            ax.text(x, y, str(node), ha='center', va='center', fontsize=node_label_size(), alpha=opacity, zorder=4)

def _draw_route(instance: Instance, ax: Axes, route: list[int]) -> None:
    for a, b in zip(route, route[1:]):
        ax.annotate(
            '',
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={'arrowstyle': '->', 'color': 'red', 'lw': 2},
        )

def plot_instance(instance: Instance, save_path: str | Path, route: list[int] | None=None, title: str | None=None, faded_nodes: set[int] | None=None, *, runtime_seconds: float | None=None, show_node_labels: bool=True) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_nodes(instance, ax, faded_nodes, show_node_labels=show_node_labels)
    if route and len(route) > 1:
        _draw_route(instance, ax, route)
        score = route_score(route, instance.scores, instance.sink, instance.source)
        length = route_length(route, instance.vertices)
        runtime_label = 'Runtime unavailable'
        if runtime_seconds is not None:
            if (isinstance(runtime_seconds, (int, float)) and not isinstance(runtime_seconds, bool)
                    and math.isfinite(runtime_seconds) and runtime_seconds >= 0):
                runtime_label = f'Runtime: {runtime_seconds:.3f} s'
            else:
                runtime_label = 'Runtime: unavailable'
        title_text = (
            f'{title}\nTotal score: {score:.2f}  {runtime_label}'
            if title
            else f"Solution\nScore: {score:.2f}  {runtime_label}  Length: {length:.2f}  Budget: {instance.budget:.2f}"
        )
        ax.set_title(title_text)
    else:
        ax.set_title(title or f'Instance\nBudget: {instance.budget:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True)
    ax.set_xlim(ax.get_ylim())
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return path

def plot_subtour(instance: Instance, save_path: str | Path, source_sink_route: list[int], cycle: list[int], title: str='Subtour') -> Path:
    """Plot a connected source-sink route and a separate closed cycle."""
    total_length = route_length(source_sink_route, instance.vertices)
    total_length += route_length(cycle, instance.vertices)
    if total_length > instance.budget:
        raise ValueError(f'Subtour drawing exceeds budget: {total_length:.2f} > {instance.budget:.2f}')
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_nodes(instance, ax)
    for a, b in zip(source_sink_route, source_sink_route[1:]):
        ax.annotate(
            '',
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={'arrowstyle': '->', 'color': 'red', 'lw': 2},
        )
    for a, b in zip(cycle, cycle[1:]):
        ax.annotate(
            '',
            xy=instance.vertices[b],
            xytext=instance.vertices[a],
            arrowprops={'arrowstyle': '->', 'color': 'purple', 'lw': 2},
        )
    cycle_nodes = set(cycle) - {instance.sink, instance.source}
    score = sum((instance.scores[node] for node in cycle_nodes))
    ax.set_title(f'{title}\nScore: {score:.2f}  Distance: {total_length:.2f}  Budget: {instance.budget:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True)
    ax.axis('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_grasp_iterations(filename: str | Path, routes: Iterable[list[int]], output_dir: str | Path, iteration_indices: Iterable[int] | None=None, iterations: int | None=None, alpha: float | None=None, seed: int | None=None, best_route: list[int] | None=None) -> list[Path]:
    """Overlay selected GRASP routes in one plot.

    Earlier routes are drawn with lower opacity and the final selected route is
    drawn darkest, making progression visible without creating one file per
    iteration.
    """
    instance = load_instance(filename)
    all_routes = list(routes)
    selected = list(range(len(all_routes))) if iteration_indices is None else list(iteration_indices)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'grasp_iterations_overlay.png'
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_nodes(instance, ax)
    reds = plt.get_cmap('Reds')
    denominator = max(1, len(selected) - 1)
    routes_to_plot = [all_routes[iteration] for iteration in selected]
    if best_route is not None:
        routes_to_plot[-1] = best_route
    for position, route in enumerate(routes_to_plot):
        opacity = 0.2 + 0.8 * position / denominator
        red_nuance = 0.45 + 0.5 * position / denominator
        for a, b in zip(route, route[1:]):
            ax.annotate(
                '',
                xy=instance.vertices[b],
                xytext=instance.vertices[a],
                arrowprops={
                    'arrowstyle': '->',
                    'color': reds(red_nuance),
                    'lw': 1.5 + 1.5 * position / denominator,
                    'alpha': opacity,
                },
            )
    final_route = routes_to_plot[-1]
    final_score = route_score(final_route, instance.scores, instance.sink, instance.source)
    final_length = route_length(final_route, instance.vertices)
    ax.set_title(f'GRASP iteration overlay ({len(selected)} steps)\nFinal score: {final_score:.2f}  Final length: {final_length:.2f}  Budget: {instance.budget:.2f}' + (f'  Iterations: {iterations}  Alpha: {alpha:.2f}  Seed: {seed}' if iterations is not None and alpha is not None else ''))
    ax.legend(
        handles=[Line2D([0], [0], color=reds(0.45 + 0.5 * position / denominator), alpha=0.2 + 0.8 * position / denominator, linewidth=1.5 + 1.5 * position / denominator, label=f'Iteration {iteration + 1}') for position, iteration in enumerate(selected)],
        loc='best',
    )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True)
    ax.axis('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return [path]

def plot_route_steps(filename: str | Path, routes: Iterable[list[int]], output: str | Path, title: str, step_label: str='Step', columns: int=4, show_budget_per_step: bool=False, figure_metadata: str | None=None) -> Path:
    """Plot every route step in a grid with a fixed number of columns."""
    instance = load_instance(filename)
    steps = list(routes)
    rows = (len(steps) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows), squeeze=False)
    axes_flat = axes.ravel()
    for index, route in enumerate(steps):
        ax = axes_flat[index]
        _draw_nodes(instance, ax)
        _draw_route(instance, ax, route)
        score = route_score(route, instance.scores, instance.sink, instance.source)
        length = route_length(route, instance.vertices)
        step_title = f'{step_label} {index + 1}\nScore: {score:.2f}  Length: {length:.2f}'
        if show_budget_per_step:
            step_title += f'\nBudget: {instance.budget:.2f}'
        ax.set_title(step_title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.grid(True)
        ax.axis('equal')
    for ax in axes_flat[len(steps):]:
        ax.axis('off')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure_title = f'{title}\nBudget: {instance.budget:.2f}'
    if figure_metadata:
        figure_title += f'  {figure_metadata}'
    fig.suptitle(figure_title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return path
