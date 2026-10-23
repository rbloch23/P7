"""Shared timeout exception for solver calls."""


class SolverTimeLimitExceeded(TimeoutError):
    """Raised when a solver reaches its configured wall-clock limit."""

    def __init__(self, runtime_seconds: float) -> None:
        self.runtime_seconds = runtime_seconds
        super().__init__(
            f"Solver exceeded its time limit after {runtime_seconds:.3f} seconds."
        )
