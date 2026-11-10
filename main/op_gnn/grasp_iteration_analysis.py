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


def build_grasp_visited_points_analysis(instances: list[dict]) -> dict:
    """Aggregate the normalized distinct points visited by k best solutions."""
    k_values = list(range(1, 11))
    mean_visited_point_index = []

    for k in k_values:
        visited_indices = []
        for instance in instances:
            best_solutions = sorted(
                instance["unique_solutions"],
                key=lambda solution: solution["score"],
                reverse=True,
            )[:k]
            visited_points = {
                point
                for solution in best_solutions
                for point in solution["route"]
            }
            total_node_count = instance.get("node_count", 0)
            if total_node_count == 0:
                total_node_count = len(
                    {
                        node
                        for solution in instance["unique_solutions"]
                        for node in solution["route"]
                    }
                )
            if total_node_count:
                visited_indices.append(len(visited_points) / total_node_count)

        mean_visited_point_index.append(
            sum(visited_indices) / len(visited_indices)
            if visited_indices
            else None
        )

    return {
        "k_values": k_values,
        "mean_visited_point_index": mean_visited_point_index,
        "instance_count": len(instances),
    }


def plot_grasp_visited_points_analysis(
    instances: list[dict],
    output_path: str | Path,
) -> Path:
    """Plot the mean cumulative visited-point index for k=1 through 10."""
    import matplotlib.pyplot as plt

    analysis = build_grasp_visited_points_analysis(instances)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    values = [
        math.nan if value is None else value
        for value in analysis["mean_visited_point_index"]
    ]
    axes.plot(
        analysis["k_values"],
        values,
        marker="o",
    )
    axes.set_xlabel("k (number of best unique GRASP solutions)")
    axes.set_ylabel("Mean visited-point index")
    axes.set_title("Normalized distinct visited points across k best GRASP solutions")
    axes.set_xticks(analysis["k_values"])
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
