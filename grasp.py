import math
import random

def load_instance(filename):

    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    budget, num_paths = map(float, lines[0].split())

    vertices = {}
    scores = {}

    for i, line in enumerate(lines[1:]):

        x, y, score = map(float, line.split())

        vertices[i] = (x, y)
        scores[i] = float(score)

    start = 0
    end = 1

    return vertices, scores, start, end, budget

def build_distance_matrix(vertices):
    n = len(vertices)
    dist = [[0] * n for _ in range(n)]

    for i in range(n):
        x1, y1 = vertices[i]

        for j in range(n):
            x2, y2 = vertices[j]
            dist[i][j] = math.hypot(x1 - x2, y1 - y2)

    return dist


def route_length(route, dist):
    return sum(
        dist[route[i]][route[i + 1]]
        for i in range(len(route) - 1)
    )


def route_score(route, scores):
    return sum(scores[i] for i in route)


def construct_solution(scores, dist, start, end, budget, alpha=0.3):

    route = [start, end]

    available = set(scores.keys()) - {start, end}

    while True:

        length = route_length(route, dist)
        candidates = []

        for node in available:

            best_ratio = -1
            best_pos = None

            for pos in range(len(route) - 1):

                a = route[pos]
                b = route[pos + 1]

                extra = (
                    dist[a][node]
                    + dist[node][b]
                    - dist[a][b]
                )

                if length + extra <= budget:

                    ratio = scores[node] / max(extra, 1e-6)

                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_pos = pos + 1

            if best_pos is not None:
                candidates.append((node, best_pos, best_ratio))

        if not candidates:
            break

        candidates.sort(key=lambda x: x[2], reverse=True)

        rcl_size = max(1, int(alpha * len(candidates)))
        node, pos, _ = random.choice(candidates[:rcl_size])

        route.insert(pos, node)
        available.remove(node)

    return route


def local_search(route, scores, dist, budget):

    improved = True

    while improved:

        improved = False
        visited = set(route)

        for node in scores:

            if node in visited:
                continue

            for pos in range(1, len(route)):

                candidate = route[:]
                candidate.insert(pos, node)

                if route_length(candidate, dist) <= budget:

                    if route_score(candidate, scores) > route_score(route, scores):
                        route = candidate
                        improved = True
                        break

            if improved:
                break

    return route


def grasp_orienteering(
    vertices,
    scores,
    start,
    end,
    budget,
    iterations=100
):

    dist = build_distance_matrix(vertices)

    best_route = None
    best_score = -1

    for _ in range(iterations):

        route = construct_solution(
            scores,
            dist,
            start,
            end,
            budget
        )

        route = local_search(
            route,
            scores,
            dist,
            budget
        )

        score = route_score(route, scores)

        if score > best_score:
            best_score = score
            best_route = route

    return best_route, best_score


vertices, scores, start, end, budget = load_instance("train/instances/train_seed6.txt")

route, score = grasp_orienteering(
    vertices,
    scores,
    start,
    end,
    budget,
    iterations=500
)

print("Route:", route)
print("Score:", score)


