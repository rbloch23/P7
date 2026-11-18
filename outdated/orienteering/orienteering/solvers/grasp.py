"""GRASP construction, local search, distance caching and the public solver adapter."""
from __future__ import annotations
import math
import random
from time import perf_counter
from orienteering.instances.data import Instance
from orienteering.instances.data import validate_route
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import route_length
EPS = 1e-09

class _Distances(dict):

    def __init__(self, vertices):
        super().__init__(vertices)
        self.distances = {(a, b): math.dist(x, y) for a, x in vertices.items() for b, y in vertices.items()}

def _distance(vertices, a, b):
    return vertices.distances[a, b] if isinstance(vertices, _Distances) else math.dist(vertices[a], vertices[b])

def _length(route, vertices):
    return sum((_distance(vertices, a, b) for a, b in zip(route, route[1:])))

def _score(route, instance):
    return sum((instance.scores[n] for n in route if n not in {instance.source, instance.sink}))

def _check_time_limit(deadline, start_time):
    if deadline is not None and perf_counter() >= deadline:
        raise SolverTimeLimitExceeded(perf_counter() - start_time)

def _best_insertion(route, node, vertices):
    return min(((
        max(
            0.0,
            _distance(vertices, u, node) + _distance(vertices, node, v) - _distance(vertices, u, v),
        ),
        pos,
    ) for pos, (u, v) in enumerate(zip(route, route[1:]), 1)))

def _fill(route, instance, alpha, rng, deadline=None, start_time=None):
    route = list(route)
    length = _length(route, instance.vertices)
    unvisited = set(instance.vertices) - set(route)
    while unvisited:
        candidates = []
        for node in sorted(unvisited):
            _check_time_limit(deadline, start_time)
            if instance.scores[node] <= 0:
                continue
            delta, pos = _best_insertion(route, node, instance.vertices)
            if length + delta <= instance.budget + EPS:
                candidates.append((node, instance.scores[node] / max(delta, EPS), pos, delta))
        if not candidates:
            break
        threshold = alpha * max((c[1] for c in candidates))
        node, _, pos, delta = rng.choice([c for c in candidates if c[1] >= threshold])
        route.insert(pos, node)
        length += delta
        unvisited.remove(node)
    return route

def _construct(instance, alpha, rng, deadline=None, start_time=None):
    return _fill([instance.source, instance.sink], instance, alpha, rng, deadline, start_time)

def _local_search(route, instance, deadline=None, start_time=None):
    route = list(route)
    while True:
        _check_time_limit(deadline, start_time)
        score = _score(route, instance)
        length = _length(route, instance.vertices)
        inserted = _fill(route, instance, 1.0, random.Random(0), deadline, start_time)
        if _score(inserted, instance) > score + EPS:
            route = inserted
            continue
        best = None
        key = (score, -length)
        unvisited = sorted(set(instance.vertices) - set(route))
        for pos in range(1, len(route) - 1):
            old = route[pos]
            u = route[pos - 1]
            v = route[pos + 1]
            old_edges = _distance(instance.vertices, u, old) + _distance(instance.vertices, old, v)
            reduced_length = length - old_edges + _distance(instance.vertices, u, v)
            reduced = route[:pos] + route[pos + 1:]
            for node in unvisited:
                _check_time_limit(deadline, start_time)
                s = score - instance.scores[old] + instance.scores[node]
                if s <= score + EPS:
                    continue
                d = length - old_edges + _distance(instance.vertices, u, node) + _distance(instance.vertices, node, v)
                if d <= instance.budget + EPS and (s, -d) > key:
                    candidate = route[:]
                    candidate[pos] = node
                    best, key = (candidate, (s, -d))
                delta, where = _best_insertion(reduced, node, instance.vertices)
                d = reduced_length + delta
                if d <= instance.budget + EPS and (s, -d) > key:
                    candidate = reduced[:]
                    candidate.insert(where, node)
                    best, key = (candidate, (s, -d))
        if best is not None:
            route = best
            continue
        best_delta = -EPS
        move = None
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route) - 1):
                _check_time_limit(deadline, start_time)
                a, b, c, d = (route[i - 1], route[i], route[j], route[j + 1])
                delta = _distance(instance.vertices, a, c) + _distance(instance.vertices, b, d) - _distance(instance.vertices, a, b) - _distance(instance.vertices, c, d)
                if delta < best_delta:
                    best_delta, move = (delta, (i, j))
        if move is None:
            return route
        i, j = move
        route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]

def _run_grasp_core(instance, iterations, alpha, k, seed=None, unique_solutions=None, time_limit_seconds=None):
    start = perf_counter()
    deadline = None if time_limit_seconds is None else start + time_limit_seconds
    best_route = [instance.source, instance.sink]
    best_score = 0.0
    history = []
    best_routes = []
    seen = set()
    try:
        vertices = _Distances(instance.vertices)
        cached = Instance(vertices, instance.scores, instance.sink, instance.source, instance.budget)
        rng = random.Random(seed)
        for iteration in range(iterations):
            _check_time_limit(deadline, start)
            route = _construct(cached, alpha, rng, deadline, start)
            metrics = validate_route(instance, route)
            if (metrics.score, -metrics.length) > (best_score, -_length(best_route, vertices)):
                best_route, best_score = (route[:], metrics.score)
            route = _local_search(route, cached, deadline, start)
            metrics = validate_route(instance, route)
            history.append(route[:])
            if (metrics.score, -metrics.length) > (best_score, -_length(best_route, vertices)):
                best_route, best_score = (route[:], metrics.score)
            key = tuple(route)
            if key not in seen:
                seen.add(key)
                if unique_solutions is not None:
                    unique_solutions.append({'iteration': iteration + 1, 'score': metrics.score, 'route': route[:]})
                best_routes.append((metrics.score, route[:]))
                best_routes.sort(key=lambda x: (-x[0], _length(x[1], vertices), tuple(x[1])))
                best_routes = best_routes[:k]
    except SolverTimeLimitExceeded as exc:
        metrics = validate_route(instance, best_route)
        ranked = {tuple(r): s for s, r in best_routes}
        ranked[tuple(best_route)] = best_score
        ranked = sorted(ranked.items(), key=lambda x: (-x[1], _length(x[0], instance.vertices), x[0]))[:k]
        exc.incumbent = {
            'route': best_route,
            'score': best_score,
            'objective': best_score,
            'length': metrics.length,
            'remaining_budget': metrics.remaining_budget,
            'runtime': perf_counter() - start,
            'optimal': False,
            'status': 'time_limit',
            'timed_out': True,
            'has_incumbent': True,
            'completed_iterations': len(history),
            'best_solutions': [{'score': s, 'route': list(r)} for r, s in ranked],
        }
        raise
    return (best_route, best_score, history, best_routes, perf_counter() - start)

def run_grasp(instance, iterations, alpha, k, seed=None):
    return _run_grasp_core(instance, iterations, alpha, k, seed)[:4]

def run_grasp_with_runtime(instance, iterations, alpha, k, seed=None, time_limit_seconds=None):
    return _run_grasp_core(instance, iterations, alpha, k, seed, time_limit_seconds=time_limit_seconds)

def run_grasp_with_unique_solutions(instance, iterations, alpha, k, seed=None):
    unique = []
    result = _run_grasp_core(instance, iterations, alpha, k, seed, unique)
    return (*result, unique)

def solve_instance_grasp(instance: Instance, iterations: int, alpha: float, k: int, seed: int, time_limit_seconds: float | None=None) -> dict:
    """Run GRASP and report runtime for the complete set of iterations."""
    route, score, _, best_routes, total_runtime = run_grasp_with_runtime(
        instance,
        iterations=iterations,
        alpha=alpha,
        k=k,
        seed=seed,
        time_limit_seconds=time_limit_seconds,
    )
    length = route_length(route, instance.vertices)
    return {
        'status': 'completed',
        'timed_out': False,
        'has_incumbent': True,
        'optimal': False,
        'route': route,
        'score': score,
        'objective': score,
        'length': length,
        'remaining_budget': instance.budget - length,
        'runtime': total_runtime,
        'best_solutions': [{'score': route_score, 'route': best_route} for route_score, best_route in best_routes],
    }
