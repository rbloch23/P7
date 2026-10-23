"""Exact Gurobi solver for the Orienteering Problem."""

from __future__ import annotations

import math
from time import perf_counter
from typing import TypedDict

from main.setup.load_instance import Instance, load_instance
from main.setup.route_length import route_length
from main.setup.route_score import route_score
from main.setup.solver_time_limit import SolverTimeLimitExceeded


class ExactResult(TypedDict):
    instance: str | None
    route: list[int]
    score: float
    length: float
    remaining_budget: float
    runtime: float
    objective: float
    optimal: bool
    mip_gap: float


def _find_selected_cycles(
    nodes: list[int],
    successors: dict[int, int],
) -> list[list[int]]:
    """Find directed cycles in a selected one-successor-per-node arc set."""
    visited = set()
    cycles = []
    for start in nodes:
        path = []
        position_by_node = {}
        node = start
        while (
            node in successors
            and node not in position_by_node
            and node not in visited
        ):
            position_by_node[node] = len(path)
            path.append(node)
            node = successors[node]
        if node in position_by_node:
            cycles.append(path[position_by_node[node]:])
        visited.update(path)
    return cycles


def solve_exact(
    instance: Instance,
    subtour_constraints: str = "lazy_sec",
    time_limit_seconds: float | None = None,
) -> ExactResult:
    """Solve one instance exactly using Gurobi.

    Gurobi is imported lazily so the rest of the project remains usable without it.
    """
    if subtour_constraints not in {"mtz", "lazy_sec"}:
        raise ValueError(
            "subtour_constraints must be either 'mtz' or 'lazy_sec'."
        )
    if time_limit_seconds is not None and (
        isinstance(time_limit_seconds, bool)
        or not math.isfinite(time_limit_seconds)
        or time_limit_seconds <= 0.0
    ):
        raise ValueError("time_limit_seconds must be a finite positive number.")

    # Tiden dækker modelopbygning, optimering og udtræk af den endelige rute.
    start_time = perf_counter()
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("The exact solver requires the optional gurobipy package") from exc

    def check_time_limit() -> None:
        if (
            time_limit_seconds is not None
            and perf_counter() - start_time >= time_limit_seconds
        ):
            raise SolverTimeLimitExceeded(perf_counter() - start_time)

    check_time_limit()
    nodes = list(instance.vertices)
    arcs = {}
    for i in nodes:
        check_time_limit()
        for j in nodes:
            if i != j:
                arcs[i, j] = math.dist(instance.vertices[i], instance.vertices[j])
    model = gp.Model("Orienteering")
    model.Params.OutputFlag = 0
    x = model.addVars(arcs, vtype=GRB.BINARY, name="x")
    y = model.addVars(nodes, vtype=GRB.BINARY, name="y")
    if subtour_constraints == "mtz":
        order = model.addVars(nodes, lb=0, ub=len(nodes), name="u")
    model.setObjective(
        gp.quicksum(instance.scores[i] * y[i] for i in nodes),
        GRB.MAXIMIZE,
    )
    model.addConstr(y[instance.source] == 1)
    model.addConstr(y[instance.sink] == 1)
    model.addConstr(
        gp.quicksum(x[instance.source, j] for j in nodes if j != instance.source)
        == 1
    )
    model.addConstr(
        gp.quicksum(x[i, instance.source] for i in nodes if i != instance.source)
        == 0
    )
    model.addConstr(
        gp.quicksum(x[i, instance.sink] for i in nodes if i != instance.sink)
        == 1
    )
    model.addConstr(
        gp.quicksum(x[instance.sink, j] for j in nodes if j != instance.sink)
        == 0
    )
    for node in nodes:
        if time_limit_seconds is not None:
            check_time_limit()
        if node in {instance.source, instance.sink}:
            continue
        model.addConstr(gp.quicksum(x[i, node] for i in nodes if i != node) == y[node])
        model.addConstr(gp.quicksum(x[node, j] for j in nodes if j != node) == y[node])
    model.addConstr(
        gp.quicksum(distance * x[i, j] for (i, j), distance in arcs.items())
        <= instance.budget
    )
    if subtour_constraints == "mtz":
        for i, j in arcs:
            if time_limit_seconds is not None:
                check_time_limit()
            if i != instance.source and j != instance.source:
                model.addConstr(
                    order[i] - order[j] + len(nodes) * x[i, j]
                    <= len(nodes) - 1
                )
        if time_limit_seconds is not None:
            remaining_time = time_limit_seconds - (perf_counter() - start_time)
            if remaining_time <= 0.0:
                raise SolverTimeLimitExceeded(perf_counter() - start_time)
            model.Params.TimeLimit = remaining_time
        model.optimize()
    else:
        model.Params.LazyConstraints = 1

        def add_subtour_constraints(callback_model, where):
            if where != GRB.Callback.MIPSOL:
                return
            selected = callback_model.cbGetSolution(x)
            successors = {
                source: target
                for (source, target), value in selected.items()
                if value > 0.5
            }
            for cycle in _find_selected_cycles(nodes, successors):
                callback_model.cbLazy(
                    gp.quicksum(
                        x[source, target]
                        for source in cycle
                        for target in cycle
                        if source != target
                    )
                    <= len(cycle) - 1
                )

        if time_limit_seconds is not None:
            remaining_time = time_limit_seconds - (perf_counter() - start_time)
            if remaining_time <= 0.0:
                raise SolverTimeLimitExceeded(perf_counter() - start_time)
            model.Params.TimeLimit = remaining_time
        model.optimize(add_subtour_constraints)
    runtime = perf_counter() - start_time
    if time_limit_seconds is not None and (
        model.Status == GRB.TIME_LIMIT or runtime > time_limit_seconds
    ):
        raise SolverTimeLimitExceeded(runtime)
    if model.SolCount == 0:
        raise RuntimeError(f"Gurobi found no feasible solution (status {model.Status})")

    route = [instance.source]
    while route[-1] != instance.sink:
        next_node = next(
            (j for j in nodes if j != route[-1] and x[route[-1], j].X > 0.5),
            None,
        )
        if next_node is None:
            raise RuntimeError("Gurobi returned a disconnected route")
        route.append(next_node)
    # Genbrug rutelængden til både afstandsfelt og resterende budget.
    route_distance = route_length(route, instance.vertices)
    return {
        "instance": None,
        "route": route,
        "score": route_score(route, instance.scores, instance.sink, instance.source),
        "length": route_distance,
        "remaining_budget": instance.budget - route_distance,
        "runtime": runtime,
        "objective": model.ObjVal,
        "optimal": model.Status == GRB.OPTIMAL,
        "mip_gap": model.MIPGap,
    }


def solve_file(filename: str) -> ExactResult:
    result = solve_exact(load_instance(filename))
    result["instance"] = str(filename)
    return result
