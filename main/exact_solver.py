"""Exact Gurobi solver for the Orienteering Problem."""

from __future__ import annotations

import math
from typing import TypedDict

from load_instance import load_instance
from route_length import route_length
from route_score import route_score


class ExactResult(TypedDict):
    instance: str | None
    route: list[int]
    score: float
    length: float
    objective: float
    optimal: bool
    mip_gap: float


def solve_exact(instance: Instance) -> ExactResult:
    """Solve one instance exactly using Gurobi.

    Gurobi is imported lazily so the rest of the project remains usable without it.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError("The exact solver requires the optional gurobipy package") from exc

    nodes = list(instance.vertices)
    arcs = {
        (i, j): math.dist(instance.vertices[i], instance.vertices[j])
        for i in nodes
        for j in nodes
        if i != j
    }
    model = gp.Model("Orienteering")
    model.Params.OutputFlag = 0
    x = model.addVars(arcs, vtype=GRB.BINARY, name="x")
    y = model.addVars(nodes, vtype=GRB.BINARY, name="y")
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
        if node in {instance.source, instance.sink}:
            continue
        model.addConstr(gp.quicksum(x[i, node] for i in nodes if i != node) == y[node])
        model.addConstr(gp.quicksum(x[node, j] for j in nodes if j != node) == y[node])
    model.addConstr(
        gp.quicksum(distance * x[i, j] for (i, j), distance in arcs.items())
        <= instance.budget
    )
    for i, j in arcs:
        if i != instance.source and j != instance.source:
            model.addConstr(order[i] - order[j] + len(nodes) * x[i, j] <= len(nodes) - 1)
    model.optimize()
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
    return {
        "instance": None,
        "route": route,
        "score": route_score(route, instance.scores, instance.sink, instance.source),
        "length": route_length(route, instance.vertices),
        "objective": model.ObjVal,
        "optimal": model.Status == GRB.OPTIMAL,
        "mip_gap": model.MIPGap,
    }


def solve_file(filename: str) -> ExactResult:
    result = solve_exact(load_instance(filename))
    result["instance"] = str(filename)
    return result
