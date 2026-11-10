"""Kør GAT-pruning efterfulgt af Exact Solver, og beregn scoregab."""

from __future__ import annotations

from statistics import mean, median
from time import perf_counter

from main.op_gnn.gat_model import GraphAttentionNetwork
from main.op_gnn.solvers.exact import solve_instance_exact
from main.op_gnn.vertex_pruning import (
    predict_relevance,
    prune_vertices,
    select_elbow_threshold,
)
from main.setup.load_instance import Instance


def evaluate_gat_exact(
    instance: Instance,
    model: GraphAttentionNetwork,
    pruning_k_percentage: float | None,
    map_size: float,
    subtour_constraints: str = "lazy_sec",
    pruning_method: str = "percentage",
    importance_threshold: float | None = None,
    elbow_weighting: dict | None = None,
    time_limit_seconds: float | None = None,
) -> dict:
    """Time GAT inference, pruning, and Exact after the model has been loaded."""
    start_time = perf_counter()
    probabilities = predict_relevance(
        instance,
        model,
        map_size,
    )
    reduced_instance, removed_nodes = prune_vertices(
        instance,
        probabilities,
        pruning_k_percentage,
        method=pruning_method,
        importance_threshold=importance_threshold,
        elbow_weighting=elbow_weighting,
    )
    # Exact Solver modtager kun de beholdte noder, men resultat-ID'er forbliver originale.
    result = solve_instance_exact(
        reduced_instance,
        subtour_constraints,
        time_limit_seconds,
    )
    result["runtime"] = perf_counter() - start_time
    result["removed_nodes"] = sorted(removed_nodes)
    result["pruned_node_count"] = len(removed_nodes)
    result["node_importance"] = {
        node: probabilities[node] for node in instance.vertices
    }
    result["retained_node_count"] = len(reduced_instance.vertices)
    if pruning_method == "elbow":
        result["selected_importance_threshold"] = select_elbow_threshold(
            instance,
            probabilities,
            elbow_weighting,
        )
    return result


def add_percentage_gaps(results: dict) -> dict:
    """Calculate score gaps against Exact, or GRASP when Exact is unavailable."""
    reference_method = "exact" if "exact" in results else "grasp"
    if reference_method not in results:
        raise ValueError("Score gaps require an Exact or GRASP reference result.")
    reference_score = results[reference_method]["score"]
    if reference_score == 0:
        for result in results.values():
            result["gap_percent"] = 0.0
        return results

    for method, result in results.items():
        result["gap_percent"] = (
            100.0 * (reference_score - result["score"]) / reference_score
        )
    return results


def summarize_comparison(instances: list[dict]) -> dict:
    """Beregn samlede kvalitets- og runtime-mål på tværs af testinstanser."""
    if not instances:
        raise ValueError("Kan ikke opsummere en tom sammenligning.")

    method_names = sorted(
        {
            method
            for instance in instances
            for method in instance["methods"]
        }
    )
    summary = {}
    for method in method_names:
        rows = [
            instance["methods"][method]
            for instance in instances
            if method in instance["methods"]
        ]
        runtimes = [row["runtime"] for row in rows]
        method_summary = {
            "instance_count": len(rows),
            "mean_objective_score": mean(
                row["objective_score"] for row in rows
            ),
            "mean_gap_percent": mean(row["gap_percent"] for row in rows),
            "median_gap_percent": median(row["gap_percent"] for row in rows),
            "mean_runtime_seconds": mean(runtimes),
            "median_runtime_seconds": median(runtimes),
            "mean_remaining_budget": mean(
                row["remaining_budget"] for row in rows
            ),
        }
        paired = [
            (
                instance["methods"][
                    "exact" if "exact" in instance["methods"] else "grasp"
                ],
                instance["methods"][method],
            )
            for instance in instances
            if method in instance["methods"]
            and (
                "exact" in instance["methods"]
                or "grasp" in instance["methods"]
            )
            and method
            != ("exact" if "exact" in instance["methods"] else "grasp")
        ]
        if paired:
            reference_methods = {
                "exact" if "exact" in instance["methods"] else "grasp"
                for instance in instances
                if method in instance["methods"]
                and (
                    "exact" in instance["methods"]
                    or "grasp" in instance["methods"]
                )
                and method
                != ("exact" if "exact" in instance["methods"] else "grasp")
            }
            reference_label = (
                next(iter(reference_methods))
                if len(reference_methods) == 1
                else "reference"
            )
            speedups = [
                reference["runtime"] / candidate["runtime"]
                for reference, candidate in paired
                if candidate["runtime"] > 0
            ]
            if speedups:
                method_summary[f"mean_speedup_vs_{reference_label}"] = mean(speedups)
            matches = sum(
                abs(reference["objective_score"] - candidate["objective_score"])
                <= 1e-9
                for reference, candidate in paired
            )
            method_summary[f"{reference_label}_match_count"] = matches
            method_summary[f"{reference_label}_match_rate"] = matches / len(paired)
            method_summary["paired_instance_count"] = len(paired)
        summary[method] = method_summary

    return {
        "instance_count": len(instances),
        "methods": summary,
    }
