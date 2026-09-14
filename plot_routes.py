import pandas as pd
import matplotlib.pyplot as plt
import os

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




def generate_plots_from_results(
    results_csv="results.csv",
    instance_folder="train",
    output_folder="plots"
):
    """
    Recreate route plots from results.csv and instance files.
    """

    os.makedirs(output_folder, exist_ok=True)

    results = pd.read_csv(results_csv)

    for _, row in results.iterrows():

        instance_name = row["instance"]

        instance_file = os.path.join(
            instance_folder,
            instance_name
        )

        if not os.path.exists(instance_file):

            print(f"Missing: {instance_file}")
            continue

        vertices, scores, start, end, budget = \
            load_instance(instance_file)

        route = [
            int(node)
            for node in str(row["route"]).split("-")
        ]

        plt.figure(figsize=(8, 6))

        max_score = max(scores.values())

        # ------------------------------------------
        # Draw nodes
        # ------------------------------------------

        for node, (px, py) in vertices.items():

            if node == start:
                color = "green"
                size = 250

            elif node == end:
                color = "orange"
                size = 250

            else:
                color = "skyblue"
                size = (
                    100 +
                    600 * scores[node] / max_score
                )

            plt.scatter(
                px,
                py,
                c=color,
                s=size,
                edgecolors="black"
            )

        # ------------------------------------------
        # Draw route
        # ------------------------------------------

        for i in range(len(route) - 1):

            n1 = route[i]
            n2 = route[i + 1]

            x1, y1 = vertices[n1]
            x2, y2 = vertices[n2]

            plt.plot(
                [x1, x2],
                [y1, y2],
                color="red",
                linewidth=2
            )

            plt.arrow(
                x1,
                y1,
                0.9 * (x2 - x1),
                0.9 * (y2 - y1),
                head_width=0.15,
                color="red",
                length_includes_head=True
            )

        # ------------------------------------------
        # Title
        # ------------------------------------------

        plt.title(
            f"{instance_name}\n"
            f"Score={row['objective']:.0f}  "
            f"Distance={row['distance']:.2f}"
        )

        plt.grid(True)
        plt.axis("equal")

        output_file = os.path.join(
            output_folder,
            instance_name.replace(".txt", ".png")
        )

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved {output_file}")

generate_plots_from_results(
    results_csv="train/results.csv",
    instance_folder="train/instances",
    output_folder="train/plots"
)