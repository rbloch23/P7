import math
import random
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# Load Instance
# ==========================================================

def load_instance(filename):

    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    budget, _ = map(float, lines[0].split())

    vertices = {}
    scores = {}

    for i, line in enumerate(lines[1:]):
        x, y, score = map(float, line.split())

        vertices[i] = (x, y)
        scores[i] = float(score)

    start = 0
    end = 1

    return vertices, scores, start, end, budget


# ==========================================================
# Distances
# ==========================================================

def build_distance_matrix(vertices):

    n = len(vertices)

    dist = [[0.0] * n for _ in range(n)]

    for i in range(n):

        x1, y1 = vertices[i]

        for j in range(n):

            x2, y2 = vertices[j]

            dist[i][j] = math.hypot(
                x1 - x2,
                y1 - y2
            )

    return dist


def route_length(route, dist):

    return sum(
        dist[route[i]][route[i + 1]]
        for i in range(len(route) - 1)
    )


def route_score(route, scores):

    return sum(scores[i] for i in route)


# ==========================================================
# Visualization
# ==========================================================

def plot_grasp_steps(
    vertices,
    scores,
    start,
    end,
    snapshots,
    title="GRASP Construction",
    save_path="grasp_steps.png"
):

    n_steps = len(snapshots)

    n_cols = 5
    n_rows = int(np.ceil(n_steps / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 5 * n_rows)
    )

    axes = np.array(axes).reshape(-1)

    max_score = max(scores.values())

    for step_idx, (step_title, route) in enumerate(snapshots):

        ax = axes[step_idx]

        # ----------------------------
        # Draw Nodes
        # ----------------------------
        for node, (x, y) in vertices.items():

            if node == start:
                color = "green"
                size = 250

            elif node == end:
                color = "orange"
                size = 250

            else:
                color = "skyblue"
                size = (
                    100
                    + 600 * scores[node] / max_score
                )

            ax.scatter(
                x,
                y,
                c=color,
                s=size,
                edgecolors="black",
                zorder=3
            )

            ax.text(
                x,
                y,
                str(node),
                fontsize=8,
                ha="center",
                va="center",
                zorder=4
            )

        # ----------------------------
        # Draw Route
        # ----------------------------
        if len(route) > 1:

            for i in range(len(route) - 1):

                n1 = route[i]
                n2 = route[i + 1]

                x1, y1 = vertices[n1]
                x2, y2 = vertices[n2]

                ax.plot(
                    [x1, x2],
                    [y1, y2],
                    color="red",
                    linewidth=2,
                    zorder=2
                )

                ax.arrow(
                    x1,
                    y1,
                    0.9 * (x2 - x1),
                    0.9 * (y2 - y1),
                    head_width=0.15,
                    color="red",
                    length_includes_head=True,
                    zorder=2
                )

        ax.set_title(step_title)

        ax.grid(True)
        ax.axis("equal")

    for i in range(n_steps, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"Saved {save_path}")


# ==========================================================
# GRASP Construction
# ==========================================================

def construct_solution(
    scores,
    dist,
    start,
    end,
    budget,
    snapshots,
    alpha=0.3
):

    route = [start, end]

    snapshots.append(
        (
            "Step 0\nInitial Route",
            route.copy()
        )
    )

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

                    ratio = (
                        scores[node]
                        / max(extra, 1e-6)
                    )

                    if ratio > best_ratio:

                        best_ratio = ratio
                        best_pos = pos + 1

            if best_pos is not None:
                candidates.append(
                    (node, best_pos, best_ratio)
                )

        if not candidates:
            break

        candidates.sort(
            key=lambda x: x[2],
            reverse=True
        )

        rcl_size = max(
            1,
            int(alpha * len(candidates))
        )

        node, pos, _ = random.choice(
            candidates[:rcl_size]
        )

        route.insert(pos, node)

        available.remove(node)

        snapshots.append(
            (
                f"Step {len(snapshots)}\nAdded Node {node}",
                route.copy()
            )
        )

    return route


# ==========================================================
# Local Search
# ==========================================================

def local_search(
    route,
    scores,
    dist,
    budget,
    snapshots
):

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

                if route_length(
                    candidate,
                    dist
                ) <= budget:

                    if route_score(
                        candidate,
                        scores
                    ) > route_score(
                        route,
                        scores
                    ):

                        route = candidate

                        snapshots.append(
                            (
                                f"Step {len(snapshots)}\nLS Added {node}",
                                route.copy()
                            )
                        )

                        improved = True
                        break

            if improved:
                break

    return route


# ==========================================================
# GRASP Main
# ==========================================================

def grasp_orienteering(
    vertices,
    scores,
    start,
    end,
    budget,
    iterations=500
):

    dist = build_distance_matrix(vertices)

    best_route = None
    best_score = -1
    best_snapshots = None

    for _ in range(iterations):

        snapshots = []

        route = construct_solution(
            scores,
            dist,
            start,
            end,
            budget,
            snapshots
        )

        route = local_search(
            route,
            scores,
            dist,
            budget,
            snapshots
        )

        score = route_score(
            route,
            scores
        )

        if score > best_score:

            best_score = score
            best_route = route
            best_snapshots = snapshots

    plot_grasp_steps(
        vertices,
        scores,
        start,
        end,
        best_snapshots,
        title="GRASP Algorithm Example",
        save_path="examples/grasp_algorithm.png"
    )

    return best_route, best_score


# ==========================================================
# Run
# ==========================================================

vertices, scores, start, end, budget = load_instance(
    "examples/example_instance.txt"
)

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