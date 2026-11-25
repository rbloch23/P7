"""Shared timeout outcomes and the optional legacy signal-timeout utility."""
from __future__ import annotations
import signal
import math
from collections.abc import Callable
from time import perf_counter
from typing import TypeVar
Result = TypeVar('Result')

class SolverTimeLimitExceeded(TimeoutError):
    """Raised when a solver reaches its configured wall-clock limit."""

    def __init__(self, runtime_seconds: float, incumbent: dict | None=None, objective_bound: float | None=None) -> None:
        self.runtime_seconds = runtime_seconds
        self.incumbent = incumbent
        # Best proven bound at the limit (Gurobi ObjBound), when the solver has one.
        self.objective_bound = objective_bound
        super().__init__(f'Solver exceeded its time limit after {runtime_seconds:.3f} seconds.')

def gat_exact_end_to_end_runtime(result: dict) -> float | None:
    """Return GAT+Exact runtime with pruning/inference counted exactly once."""
    runtime = result.get('runtime')
    pruning_runtime = result.get('pruning_runtime')
    valid_pruning_runtime = (
        isinstance(pruning_runtime, (int, float))
        and not isinstance(pruning_runtime, bool)
        and math.isfinite(pruning_runtime)
        and pruning_runtime >= 0
    )
    if isinstance(runtime, (int, float)) and not isinstance(runtime, bool):
        if math.isfinite(runtime) and runtime >= 0:
            if result.get('runtime_includes_pruning') is True:
                return float(runtime)
            if valid_pruning_runtime:
                return float(runtime + pruning_runtime)
            return float(runtime)
    if valid_pruning_runtime:
        return float(pruning_runtime)
    return None

def run_with_timeout(solver: Callable[[], Result], time_limit_seconds: float | None) -> Result:
    """Run any solver with one shared wall-clock timeout."""
    if time_limit_seconds is None:
        return solver()
    if isinstance(time_limit_seconds, bool) or not isinstance(time_limit_seconds, (int, float)) or (not math.isfinite(time_limit_seconds)) or (time_limit_seconds <= 0):
        raise ValueError('time_limit_seconds must be a finite positive number.')
    start_time = perf_counter()

    def handle_timeout(_signum: int, _frame: object) -> None:
        raise SolverTimeLimitExceeded(perf_counter() - start_time)
    if not hasattr(signal, 'SIGALRM'):
        raise RuntimeError('Use cooperative solver deadlines on this platform.')
    previous_handler = signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(time_limit_seconds))
    try:
        return solver()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
