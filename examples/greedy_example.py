import os
import math
import numpy as np
import matplotlib.pyplot as plt


def load_instance(filename):
    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    budget, num_paths = map(float, lines[0].split())

    vertices = {}
    scores = {}

    for i, line in enumerate(lines[1:]):
        x, y, score = map(float, line.split())
        vertices[i] = (x, y)
        scores[i] = int(score)

    start = 0
    end = 1

    return vertices, scores, start, end, budget


def euclidean(p1, p2):
    return math.dist(p1, p2)


def greedy_orienteering(vertices, scores, start, end, budget):
    """
    Greedy score/distance heuristic.
    Returns:
        final_route
        snapshots
    """

    current = start
    remaining_budget = budget

    unvisited = set(vertices.keys()) - {start, end}

    route = [start]

    # Step 0 = blank graph
    snapshots = [[]]

    while unvisited:

        feasible = []

        for u in unvisited:

            travel_cost = euclidean(
                vertices[current],
                vertices[u]
            )

            return_cost = euclidean(
                vertices[u],
                vertices[end]
            )

            if travel_cost + return_cost <= remaining_budget:

                ratio = scores[u] / travel_cost

                feasible.append(
                    (u, ratio, travel_cost)
                )

        if not feasible:
            break

        best_node, _, best_cost = max(
            feasible,
            key=lambda x: x[1]
        )

        route.append(best_node)

        snapshots.append(route.copy())

        remaining_budget -= best_cost

        current = best_node

        unvisited.remove(best_node)

    route.append(end)

    snapshots.append(route.copy())

    return route, snapshots


def plot_greedy_steps(
    vertices,
    scores,
    start,
    end,
    snapshots,
    title="Greedy Construction",
    save_path="greedy_steps.png"
):

    n_steps = len(snapshots)

    n_rows = 2
    n_cols = int(np.ceil(n_steps / n_rows))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 5 * n_rows)
    )

    axes = np.array(axes).reshape(-1)

    max_score = max(scores.values())

    for step_idx, route in enumerate(snapshots):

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
        # Draw Current Route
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

        if step_idx == 0:
            ax.set_title("Step 0\nBlank Graph")
        elif step_idx == n_steps - 1:
            ax.set_title(f"Step {step_idx}\nFinal Route")
        else:
            ax.set_title(
                f"Step {step_idx}\nAdded Node {route[-1]}"
            )

        ax.grid(True)
        ax.axis("equal")

    # Hide unused subplots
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


# ==================================================
# Example Usage
# ==================================================

instance_file = "examples/greedy_example_instance.txt"

vertices, scores, start, end, budget = load_instance(
    instance_file
)

route, snapshots = greedy_orienteering(
    vertices,
    scores,
    start,
    end,
    budget
)

plot_greedy_steps(
    vertices,
    scores,
    start,
    end,
    snapshots,
    title=os.path.basename(instance_file),
    save_path="greedy_construction.png"
)