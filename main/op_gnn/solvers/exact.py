"""Adapter til Exact Solver med alle mål, der skal gemmes for en instans."""

from main.setup.load_instance import Instance
from main.setup.exact_solver import solve_exact


def solve_instance_exact(instance: Instance) -> dict:
    """Kør den eksisterende Gurobi-løser og returnér dens gemmeklare resultat."""
    # Adapteren holder eksperimentkoden uafhængig af solverens implementering.
    return solve_exact(instance)
