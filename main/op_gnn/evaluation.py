"""Kør GAT-pruning efterfulgt af Exact Solver, og beregn scoregab."""

from __future__ import annotations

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
