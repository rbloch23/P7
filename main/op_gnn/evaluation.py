"""Kør GAT-pruning efterfulgt af Exact Solver, og beregn scoregab."""

from __future__ import annotations

from statistics import mean, median
from time import perf_counter

from main.op_gnn.solvers.exact import solve_instance_exact
from main.op_gnn.vertex_pruning import predict_relevance, prune_vertices
from main.setup.load_instance import Instance


def evaluate_gat_exact(
    instance: Instance,
    model_path: str,
    gat_settings: dict,
    pruning_k_percentage: float,
    map_size: float,
) -> dict:
    """Mål samlet inferens- og Exact-runtime på den reducerede instans."""
    # Runtime starter før inferens, så den afspejler den samlede GAT+Exact-metode.
    start_time = perf_counter()
    probabilities = predict_relevance(
        instance,
        model_path,
        gat_settings,
        map_size,
    )
    reduced_instance, removed_nodes = prune_vertices(
        instance,
        probabilities,
        pruning_k_percentage,
    )
    # Exact Solver modtager kun de beholdte noder, men resultat-ID'er forbliver originale.
    result = solve_instance_exact(reduced_instance)
    result["runtime"] = perf_counter() - start_time
    result["removed_nodes"] = sorted(removed_nodes)
    result["retained_node_count"] = len(reduced_instance.vertices)
    return result


def add_percentage_gaps(results: dict) -> dict:
    """Mål hver valgt metode som procentvis afvigelse fra Exact-resultatet."""
    # Et positivt gab betyder, at metoden fandt en lavere score end Exact Solver.
    exact_score = results["exact"]["score"]
    if exact_score == 0:
        for result in results.values():
            result["gap_percent"] = 0.0
        return results

    for method, result in results.items():
        result["gap_percent"] = 100.0 * (exact_score - result["score"]) / exact_score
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
        if method != "exact":
            paired = [
                (instance["methods"]["exact"], instance["methods"][method])
                for instance in instances
                if "exact" in instance["methods"]
                and method in instance["methods"]
            ]
            if paired:
                speedups = [
                    exact["runtime"] / candidate["runtime"]
                    for exact, candidate in paired
                    if candidate["runtime"] > 0
                ]
                if speedups:
                    method_summary["mean_speedup_vs_exact"] = mean(speedups)
                exact_matches = sum(
                    abs(
                        exact["objective_score"]
                        - candidate["objective_score"]
                    )
                    <= 1e-9
                    for exact, candidate in paired
                )
                method_summary["exact_match_count"] = exact_matches
                method_summary["exact_match_rate"] = (
                    exact_matches / len(paired)
                )
                method_summary["paired_instance_count"] = len(paired)
        summary[method] = method_summary

    return {
        "instance_count": len(instances),
        "methods": summary,
    }
