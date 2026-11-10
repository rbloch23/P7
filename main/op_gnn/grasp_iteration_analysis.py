"""Plot unique GRASP solution quality by discovery iteration and rank."""

from __future__ import annotations

import math
from pathlib import Path


def _rank_score(
    solutions: list[dict],
    iteration_count: int,
    rank: int,
) -> float | None:
    available = sorted(
        (
            solution["score"]
            for solution in solutions
            if solution["iteration"] <= iteration_count
        ),
        reverse=True,
    )
    return available[rank - 1] if len(available) >= rank else None


def _score_as_percent_of_reference(score: float, reference_score: float) -> float:
    if reference_score == 0:
        if score == 0:
            return 100.0
        raise ValueError(
            "A positive GRASP score cannot be compared with a zero reference score."
        )
    return 100.0 * score / reference_score


def build_grasp_iteration_analysis(
    instances: list[dict],
    iteration_counts: list[int],
    k_values: list[int],
) -> dict:
    """Aggregate kth-best unique solution quality, treating a missing rank as zero."""
    rows = []
    for instance in instances:
        solutions = instance["unique_solutions"]
        exact = instance.get("exact")
        reference_method = "exact" if exact is not None else "grasp"
        reference_score = (
            exact["score"]
            if exact is not None
            else max((solution["score"] for solution in solutions), default=0.0)
        )
        rows.append(
            {
                "instance_id": instance["instance_id"],
                "reference_method": reference_method,
                "reference_score": reference_score,
                "unique_solutions": solutions,
            }
        )

    series = []
    for k in k_values:
        for iteration_count in iteration_counts:
            ranked_scores = [
                _rank_score(row["unique_solutions"], iteration_count, k)
                for row in rows
            ]
            values = [
                _score_as_percent_of_reference(score, row["reference_score"])
                for row, score in zip(rows, ranked_scores)
                if score is not None
            ]
            series.append(
                {
                    "iterations": iteration_count,
                    "k": k,
                    "mean_1_minus_gap_percent": (
                        sum(values) / len(values) if values else None
                    ),
                    "instance_count": len(values),
                    "missing_rank_count": sum(
                        score is None for score in ranked_scores
                    ),
                }
            )

    return {
        "metric": "100 * kth_best_unique_grasp_score / reference_score",
        "iteration_counts": iteration_counts,
        "k_values": k_values,
        "instances": [
            {
                "instance_id": row["instance_id"],
                "reference_method": row["reference_method"],
                "reference_score": row["reference_score"],
                "unique_solution_count": len(row["unique_solutions"]),
            }
            for row in rows
        ],
        "series": series,
    }


def plot_grasp_iteration_analysis(
    analysis: dict,
    output_path: str | Path,
) -> Path:
    """Save the mean kth-best solution quality plot and return its path."""
    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis["iteration_counts"]:
        values_by_k = {
            row["k"]: row["mean_1_minus_gap_percent"]
            for row in analysis["series"]
            if row["iterations"] == iteration_count
        }
        values = [
            (
                math.nan
                if values_by_k.get(k) is None
                else values_by_k[k]
            )
            for k in analysis["k_values"]
        ]
        axes.plot(
            analysis["k_values"],
            values,
            marker="o",
            label=f"{iteration_count} GRASP iterations",
        )
    axes.set_xlabel("k (rank of unique GRASP solution)")
    axes.set_ylabel("1 - gap (%)")
    axes.set_title("GRASP unique-solution quality by iteration count")
    axes.set_xticks(analysis["k_values"])
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def build_grasp_solution_count_analysis(
    instances: list[dict],
    iteration_counts: list[int],
    k_values: list[int],
) -> dict:
    """Calculate the percentage of instances with at least k solutions."""
    series = []
    instance_count = len(instances)
    for iteration_count in iteration_counts:
        counts = [
            sum(
                solution["iteration"] <= iteration_count
                for solution in instance["unique_solutions"]
            )
            for instance in instances
        ]
        for k in k_values:
            found_count = sum(count >= k for count in counts)
            series.append(
                {
                    "iterations": iteration_count,
                    "k": k,
                    "instance_percentage": (
                        100.0 * found_count / instance_count
                        if instance_count
                        else None
                    ),
                    "instance_count": instance_count,
                }
            )
    return {
        "metric": "percentage of instances with at least k unique solutions",
        "iteration_counts": iteration_counts,
        "k_values": k_values,
        "series": series,
    }


def plot_grasp_solution_count_analysis(
    analysis: dict,
    output_path: str | Path,
) -> Path:
    """Plot the percentage of instances reaching each solution count."""
    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis["iteration_counts"]:
        values = [
            row["instance_percentage"]
            for row in analysis["series"]
            if row["iterations"] == iteration_count
        ]
        axes.plot(
            analysis["k_values"],
            values,
            marker="o",
            label=f"{iteration_count} GRASP iterations",
        )
    axes.set_xlabel("k (minimum number of unique solutions)")
    axes.set_ylabel("Instances with at least k solutions (%)")
    axes.set_title("GRASP unique-solution coverage by iteration count")
    axes.set_xticks(analysis["k_values"])
    axes.set_ylim(0.0, 100.0)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def build_grasp_visited_points_analysis(
    instances: list[dict],
    iteration_counts: list[int] | None = None,
) -> dict:
    """Aggregate visited-point indices relative to each instance's best route."""
    k_values = list(range(1, 11))
    iteration_counts = iteration_counts or [None]
    series = []

    for iteration_count in iteration_counts:
        for k in k_values:
            visited_indices = []
            for instance in instances:
                all_solutions = instance["unique_solutions"]
                best_solution = max(
                    all_solutions,
                    key=lambda solution: solution["score"],
                    default=None,
                )
                best_solution_node_count = (
                    len(set(best_solution["route"])) if best_solution else 0
                )
                available_solutions = [
                    solution
                    for solution in all_solutions
                    if iteration_count is None
                    or solution.get("iteration", 0) <= iteration_count
                ]
                best_solutions = sorted(
                    available_solutions,
                    key=lambda solution: solution["score"],
                    reverse=True,
                )[:k]
                visited_points = {
                    point
                    for solution in best_solutions
                    for point in solution["route"]
                }
                if best_solution_node_count:
                    visited_indices.append(
                        100.0 * len(visited_points) / best_solution_node_count
                    )
            series.append(
                {
                    "iterations": iteration_count,
                    "k": k,
                    "mean_visited_point_index": (
                        sum(visited_indices) / len(visited_indices)
                        if visited_indices
                        else None
                    ),
                    "instance_count": len(visited_indices),
                }
            )

    first_iteration_series = [
        row["mean_visited_point_index"]
        for row in series
        if row["iterations"] == iteration_counts[0]
    ]
    return {
        "iteration_counts": iteration_counts,
        "k_values": k_values,
        "series": series,
        "mean_visited_point_index": first_iteration_series,
        "instance_count": len(instances),
    }


def plot_grasp_visited_points_analysis(
    instances: list[dict],
    output_path: str | Path,
    iteration_counts: list[int] | None = None,
) -> Path:
    """Plot one mean cumulative visited-point index curve per iteration count."""
    import matplotlib.pyplot as plt

    analysis = build_grasp_visited_points_analysis(instances, iteration_counts)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis["iteration_counts"]:
        values = [
            math.nan
            if row["mean_visited_point_index"] is None
            else row["mean_visited_point_index"]
            for row in analysis["series"]
            if row["iterations"] == iteration_count
        ]
        axes.plot(
            analysis["k_values"],
            values,
            marker="o",
            label=(
                "All available iterations"
                if iteration_count is None
                else f"{iteration_count} GRASP iterations"
            ),
        )
    axes.set_xlabel("k (number of best unique GRASP solutions)")
    axes.set_ylabel("Mean visited-point index (%)")
    axes.set_title("Distinct visited points across k best GRASP solutions")
    axes.set_xticks(analysis["k_values"])
    finite_values = [
        row["mean_visited_point_index"]
        for row in analysis["series"]
        if row["mean_visited_point_index"] is not None
    ]
    minimum = min(finite_values, default=0.0)
    maximum = max(finite_values, default=100.0)
    axes.set_ylim(
        max(0.0, minimum * 0.95),
        max(100.0, maximum) * 1.05,
    )
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
