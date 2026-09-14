import math
import os
import csv
import gurobipy as gp
from gurobipy import GRB

# ==================================================
# SETTINGS
# ==================================================

PLOT_RESULTS = False
INSTANCE_FOLDER = "Train"

if PLOT_RESULTS:
    import matplotlib.pyplot as plt

# ==================================================
# LOAD INSTANCE
# ==================================================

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


# ==================================================
# SOLVE ONE INSTANCE
# ==================================================

def solve_instance(filename):

    vertices, scores, start, end, budget = load_instance(filename)

    nodes = list(vertices.keys())

    print("\nLoaded:", filename)
    print("Nodes:", len(nodes))
    print("Budget:", budget)

    # ==================================================
    # DISTANCES
    # ==================================================

    dist = {}

    for i in nodes:
        for j in nodes:

            if i != j:

                xi, yi = vertices[i]
                xj, yj = vertices[j]

                dist[i, j] = math.hypot(
                    xi - xj,
                    yi - yj
                )

    # ==================================================
    # MODEL
    # ==================================================

    m = gp.Model("Orienteering")
    m.Params.OutputFlag = 0

    # edge variables
    x = m.addVars(
        dist.keys(),
        vtype=GRB.BINARY,
        name="x"
    )

    # visit variables
    y = m.addVars(
        nodes,
        vtype=GRB.BINARY,
        name="y"
    )

    # MTZ variables
    u = m.addVars(
        nodes,
        lb=0,
        ub=len(nodes),
        name="u"
    )

    # ==================================================
    # OBJECTIVE
    # ==================================================

    m.setObjective(
        gp.quicksum(
            scores[i] * y[i]
            for i in nodes
        ),
        GRB.MAXIMIZE
    )

    # ==================================================
    # START NODE
    # ==================================================

    m.addConstr(y[start] == 1)

    m.addConstr(
        gp.quicksum(
            x[start, j]
            for j in nodes
            if j != start
        ) == 1
    )

    m.addConstr(
        gp.quicksum(
            x[i, start]
            for i in nodes
            if i != start
        ) == 0
    )

    # ==================================================
    # END NODE
    # ==================================================

    m.addConstr(y[end] == 1)

    m.addConstr(
        gp.quicksum(
            x[i, end]
            for i in nodes
            if i != end
        ) == 1
    )

    m.addConstr(
        gp.quicksum(
            x[end, j]
            for j in nodes
            if j != end
        ) == 0
    )

    # ==================================================
    # FLOW CONSERVATION
    # ==================================================

    for k in nodes:

        if k in [start, end]:
            continue

        m.addConstr(
            gp.quicksum(
                x[i, k]
                for i in nodes
                if i != k
            )
            == y[k]
        )

        m.addConstr(
            gp.quicksum(
                x[k, j]
                for j in nodes
                if j != k
            )
            == y[k]
        )

    # ==================================================
    # TRAVEL BUDGET
    # ==================================================

    m.addConstr(
        gp.quicksum(
            dist[i, j] * x[i, j]
            for i, j in dist
        ) <= budget
    )

    # ==================================================
    # MTZ SUBTOUR ELIMINATION
    # ==================================================

    N = len(nodes)

    for i in nodes:

        if i == start:
            continue

        for j in nodes:

            if j == start or i == j:
                continue

            if (i, j) in dist:

                m.addConstr(
                    u[i]
                    - u[j]
                    + N * x[i, j]
                    <= N - 1
                )

    # ==================================================
    # SOLVE
    # ==================================================

    m.optimize()

    if m.SolCount == 0:

        return {
            "instance": os.path.basename(filename),
            "status": m.Status,
            "objective": None
        }

    # ==================================================
    # EXTRACT ROUTE
    # ==================================================

    route = [start]
    current = start

    while current != end:

        found = False

        for j in nodes:

            if current == j:
                continue

            if (
                (current, j) in x
                and x[current, j].X > 0.5
            ):
                route.append(j)
                current = j
                found = True
                break

        if not found:
            break

    total_distance = sum(
        dist[route[i], route[i + 1]]
        for i in range(len(route) - 1)
    )

    print("Objective:", m.ObjVal)
    print("Distance:", round(total_distance, 2))

    # ==================================================
    # OPTIONAL PLOTTING
    # ==================================================

    if PLOT_RESULTS:

        plt.figure(figsize=(8, 6))

        max_score = max(scores.values())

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
                    600 * (scores[node] / max_score)
                )

            plt.scatter(
                px,
                py,
                c=color,
                s=size
            )

        for i in range(len(route) - 1):

            n1 = route[i]
            n2 = route[i + 1]

            x1, y1 = vertices[n1]
            x2, y2 = vertices[n2]

            plt.plot(
                [x1, x2],
                [y1, y2],
                color="red",
                linewidth=1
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

        plt.title(
            f"Optimal Orienteering Route\n"
            f"Score = {m.ObjVal:.0f}, "
            f"Distance = {total_distance:.2f}"
        )

        plt.grid(True)
        plt.axis("equal")
        plt.show()

    # ==================================================
    # RETURN RESULTS
    # ==================================================

    return {
        "instance": os.path.basename(filename),
        "status": m.Status,
        "objective": m.ObjVal,
        "best_bound": m.ObjBound,
        "gap": m.MIPGap,
        "runtime_sec": m.Runtime,
        "node_count": m.NodeCount,
        "solutions_found": m.SolCount,
        "distance": total_distance,
        "nodes_in_route": len(route),
        "route": "-".join(map(str, route))
    }


# ==================================================
# RUN ALL INSTANCES
# ==================================================

files = sorted([
    os.path.join(INSTANCE_FOLDER, f)
    for f in os.listdir(INSTANCE_FOLDER)
    if f.endswith(".txt")
])

results = []

for file in files:

    try:

        print(f"\nSolving {file}")

        result = solve_instance(file)

        results.append(result)

    except Exception as e:

        print(f"Error solving {file}: {e}")

# ==================================================
# EXPORT CSV
# ==================================================

with open("results.csv", "w", newline="") as csvfile:

    fieldnames = [
        "instance",
        "status",
        "objective",
        "best_bound",
        "gap",
        "runtime_sec",
        "node_count",
        "solutions_found",
        "distance",
        "nodes_in_route",
        "route"
    ]

    writer = csv.DictWriter(
        csvfile,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)

print(
    f"\nFinished. Results saved to results.csv"
)