"""Gurobi exact formulations, route extraction and the public solver adapter."""
from __future__ import annotations
import math
from time import perf_counter
from typing import TypedDict
from orienteering.instances.data import Instance, load_instance
from orienteering.instances.data import route_length
from orienteering.instances.data import route_score
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import validate_route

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

def _find_selected_cycles(nodes: list[int], successors: dict[int, int]) -> list[list[int]]:
    """Find directed cycles in a selected one-successor-per-node arc set."""
    visited = set()
    cycles = []
    for start in nodes:
        path = []
        position_by_node = {}
        node = start
        while node in successors and node not in position_by_node and (node not in visited):
            position_by_node[node] = len(path)
            path.append(node)
            node = successors[node]
        if node in position_by_node:
            cycles.append(path[position_by_node[node]:])
        visited.update(path)
    return cycles

def _objective_bound(model) -> float | None:
    """Gurobi's best proven upper bound (maximisation), or None if unavailable."""
    try:
        value = float(model.ObjBound)
    except Exception:  # Attribute unavailable, e.g. stopped before the root relaxation.
        return None
    return value if math.isfinite(value) else None


def trivial_incumbent(instance: Instance, runtime: float) -> dict | None:
    """Source->sink fallback used when a solver times out without any solution."""
    route = [instance.source, instance.sink]
    try:
        metrics = validate_route(instance, route)
    except Exception:  # Source->sink itself exceeds the budget.
        return None
    return {
        'route': route,
        'score': metrics.score,
        'objective': metrics.score,
        'length': metrics.length,
        'remaining_budget': metrics.remaining_budget,
        'runtime': runtime,
        'optimal': False,
        'status': 'time_limit',
        'timed_out': True,
        'has_incumbent': True,
        'trivial_fallback': True,
    }


def solve_exact(instance: Instance, subtour_constraints: str='lazy_sec', time_limit_seconds: float | None=None) -> ExactResult:
    """Solve one instance exactly using Gurobi.

    Gurobi is imported lazily so the rest of the project remains usable without it.
    """
    start_time = perf_counter()
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError('The exact solver requires the optional gurobipy package') from exc
    nodes = list(instance.vertices)
    arcs = {}
    for i in nodes:
        for j in nodes:
            if i != j:
                arcs[i, j] = math.dist(instance.vertices[i], instance.vertices[j])
    model = gp.Model('Orienteering')
    model.Params.OutputFlag = 0
    if time_limit_seconds is not None:
        model.Params.TimeLimit = float(time_limit_seconds)
    x = model.addVars(arcs, vtype=GRB.BINARY, name='x')
    y = model.addVars(nodes, vtype=GRB.BINARY, name='y')
    if subtour_constraints == 'mtz':
        order = model.addVars(nodes, lb=0, ub=len(nodes), name='u')
    model.setObjective(
        gp.quicksum((instance.scores[i] * y[i] for i in nodes if i not in {instance.source, instance.sink})),
        GRB.MAXIMIZE,
    )
    model.addConstr(y[instance.source] == 1)
    model.addConstr(y[instance.sink] == 1)
    model.addConstr(gp.quicksum((x[instance.source, j] for j in nodes if j != instance.source)) == 1)
    model.addConstr(gp.quicksum((x[i, instance.source] for i in nodes if i != instance.source)) == 0)
    model.addConstr(gp.quicksum((x[i, instance.sink] for i in nodes if i != instance.sink)) == 1)
    model.addConstr(gp.quicksum((x[instance.sink, j] for j in nodes if j != instance.sink)) == 0)
    for node in nodes:
        if node in {instance.source, instance.sink}:
            continue
        model.addConstr(gp.quicksum((x[i, node] for i in nodes if i != node)) == y[node])
        model.addConstr(gp.quicksum((x[node, j] for j in nodes if j != node)) == y[node])
    model.addConstr(gp.quicksum((distance * x[i, j] for (i, j), distance in arcs.items())) <= instance.budget)
    if subtour_constraints == 'mtz':
        for i, j in arcs:
            if i != instance.source and j != instance.source:
                model.addConstr(order[i] - order[j] + len(nodes) * x[i, j] <= len(nodes) - 1)
        if time_limit_seconds is not None:
            model.Params.TimeLimit = max(1e-06, time_limit_seconds - (perf_counter() - start_time))
        model.optimize()
    else:
        model.Params.LazyConstraints = 1

        def add_subtour_constraints(callback_model, where):
            if where != GRB.Callback.MIPSOL:
                return
            selected = callback_model.cbGetSolution(x)
            successors = {source: target for (source, target), value in selected.items() if value > 0.5}
            for cycle in _find_selected_cycles(nodes, successors):
                callback_model.cbLazy(gp.quicksum((x[source, target] for source in cycle for target in cycle if source != target)) <= len(cycle) - 1)
        if time_limit_seconds is not None:
            model.Params.TimeLimit = max(1e-06, time_limit_seconds - (perf_counter() - start_time))
        model.optimize(add_subtour_constraints)
    runtime = perf_counter() - start_time
    timed_out = model.Status == GRB.TIME_LIMIT
    objective_bound = _objective_bound(model)
    if model.SolCount == 0:
        status = model.Status
        model.dispose()
        if timed_out:
            incumbent = trivial_incumbent(instance, perf_counter() - start_time)
            if incumbent is not None:
                incumbent['objective_bound'] = objective_bound
            raise SolverTimeLimitExceeded(perf_counter() - start_time, incumbent, objective_bound)
        raise RuntimeError(f'Gurobi found no feasible solution (status {status}).')
    route = [instance.source]
    while route[-1] != instance.sink:
        next_node = next((j for j in nodes if j != route[-1] and x[route[-1], j].X > 0.5), None)
        if next_node is None:
            raise RuntimeError('Gurobi returned a disconnected route')
        if next_node in route or len(route) >= len(nodes):
            model.dispose()
            raise RuntimeError('Cyclic solver route.')
        route.append(next_node)
    route_distance = route_length(route, instance.vertices)
    validate_route(instance, route)
    result = {
        'status': 'time_limit' if timed_out else 'optimal' if model.Status == GRB.OPTIMAL else 'feasible',
        'timed_out': timed_out,
        'has_incumbent': True,
        'optimization_runtime': model.Runtime,
        'instance': None,
        'route': route,
        'score': route_score(route, instance.scores, instance.sink, instance.source),
        'length': route_distance,
        'remaining_budget': instance.budget - route_distance,
        'runtime': runtime,
        'objective': model.ObjVal,
        'optimal': model.Status == GRB.OPTIMAL,
        'mip_gap': model.MIPGap if math.isfinite(model.MIPGap) else None,
        'objective_bound': objective_bound,
    }
    result['runtime'] = perf_counter() - start_time
    model.dispose()
    if timed_out:
        raise SolverTimeLimitExceeded(result['runtime'], result, objective_bound)
    return result

def solve_file(filename: str) -> ExactResult:
    result = solve_exact(load_instance(filename))
    result['instance'] = str(filename)
    return result

def solve_instance_exact(instance: Instance, subtour_constraints: str='lazy_sec', time_limit_seconds: float | None=None) -> dict:
    """Kør den eksisterende Gurobi-løser og returnér dens gemmeklare resultat."""
    return solve_exact(instance, subtour_constraints, time_limit_seconds)
