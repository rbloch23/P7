"""Adapter til GRASP, som gemmer den bedste rute og de K bedste kandidater."""

from main.setup.grasp_solver import run_grasp_with_runtime
from main.setup.load_instance import Instance
from main.setup.route_length import route_length


def solve_instance_grasp(
    instance: Instance,
    iterations: int,
    alpha: float,
    k: int,
    seed: int,
) -> dict:
    """Kør GRASP og medtag alene den bedste iterations runtime som hovedruntime."""
    # Den valgfrie udvidelse efterlader det hidtidige firefelts solver-resultat intakt.
    route, score, _, best_routes, best_runtime = run_grasp_with_runtime(
        instance,
        iterations=iterations,
        alpha=alpha,
        k=k,
        seed=seed,
    )
    # Beregn budgetforbruget for netop den bedste rute, som adapteren returnerer.
    length = route_length(route, instance.vertices)
    return {
        "route": route,
        "score": score,
        "objective": score,
        "length": length,
        "remaining_budget": instance.budget - length,
        "runtime": best_runtime,
        "best_solutions": [
            {"score": route_score, "route": best_route}
            for route_score, best_route in best_routes
        ],
    }
