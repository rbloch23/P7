import math
import matplotlib.pyplot as plt


def load_instance(filename):

    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    budget, _ = map(float, lines[0].split())

    vertices = {}
    scores = {}

    for i, line in enumerate(lines[1:]):
        x, y, score = map(float, line.split())

        vertices[i] = (x, y)
        scores[i] = int(score)

    start = 0
    end = 1

    return vertices, scores, start, end, budget


def plot_step_0(
    vertices,
    scores,
    start,
    end,
    save_path="blank_graph.png"
):

    fig, ax = plt.subplots(figsize=(6, 6))

    max_score = max(scores.values())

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

    ax.set_title("Example Instance")

    ax.grid(True)
    ax.axis("equal")
    ax.margins(0.15)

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

instance_file = "examples/example_instance.txt"

vertices, scores, start, end, budget = load_instance(
    instance_file
)

plot_step_0(
    vertices,
    scores,
    start,
    end,
    save_path="examples/blank_graph.png"
)