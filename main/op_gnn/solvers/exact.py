"""Adapter til Exact Solver med alle mål, der skal gemmes for en instans."""

from __future__ import annotations

from main.setup.load_instance import Instance
from main.setup.exact_solver import solve_exact


def solve_instance_exact(
    instance: Instance,
    subtour_constraints: str = "lazy_sec",
    time_limit_seconds: float | None = None,
) -> dict:
    """Kør den eksisterende Gurobi-løser og returnér dens gemmeklare resultat."""
    # Adapteren holder eksperimentkoden uafhængig af solverens implementering.
    return solve_exact(instance, subtour_constraints, time_limit_seconds)
