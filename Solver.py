import math
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ==================================================
# DATA
# ==================================================

def load_instance(filename):

    with open(filename) as f:
        lines = [line.strip() for line in f if line.strip()]

    # First line: Tmax P
    budget, num_paths = map(float, lines[0].split())

    vertices = {}
    scores = {}

    # Remaining lines: x y score
    for i, line in enumerate(lines[1:]):

        x, y, score = map(float, line.split())

        vertices[i] = (x, y)
        scores[i] = int(score)

    start = 0
    end = 1

    return vertices, scores, start, end, budget

# Hide the Tkinter root window
# and force the file dialog to appear in front of Spyder
root = Tk()
root.withdraw()

root.attributes("-topmost", True)

filename = askopenfilename(
    title="Select Orienteering Instance",
    filetypes=[
        ("Text files", "*.txt"),
        ("All files", "*.*")
    ],
    parent=root
)

root.attributes("-topmost", False)
root.destroy()

if not filename:
    print("No file selected.")
    quit()

vertices, scores, start, end, budget = load_instance(filename)

nodes = list(vertices.keys())

print("Nodes:", len(nodes))
print("Start:", start)
print("End:", end)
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
            dist[i, j] = math.hypot(xi - xj, yi - yj)

# ==================================================
# MODEL
# ==================================================

m = gp.Model("Orienteering")

# edge variables
x = m.addVars(dist.keys(), vtype=GRB.BINARY, name="x")

# visit variables
y = m.addVars(nodes, vtype=GRB.BINARY, name="y")

# MTZ variables
u = m.addVars(nodes, lb=0, ub=len(nodes), name="u")

# ==================================================
# OBJECTIVE
# ==================================================

m.setObjective(
    gp.quicksum(scores[i] * y[i] for i in nodes),
    GRB.MAXIMIZE
)

# ==================================================
# START NODE
# ==================================================

m.addConstr(y[start] == 1)

m.addConstr(
    gp.quicksum(x[start, j]
                for j in nodes if j != start) == 1
)

m.addConstr(
    gp.quicksum(x[i, start]
                for i in nodes if i != start) == 0
)

# ==================================================
# END NODE
# ==================================================

m.addConstr(y[end] == 1)

m.addConstr(
    gp.quicksum(x[i, end]
                for i in nodes if i != end) == 1
)

m.addConstr(
    gp.quicksum(x[end, j]
                for j in nodes if j != end) == 0
)

# ==================================================
# FLOW CONSERVATION
# ==================================================

for k in nodes:

    if k in [start, end]:
        continue

    m.addConstr(
        gp.quicksum(x[i, k]
                    for i in nodes
                    if i != k)
        == y[k]
    )

    m.addConstr(
        gp.quicksum(x[k, j]
                    for j in nodes
                    if j != k)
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
                u[i] - u[j] + N * x[i, j]
                <= N - 1
            )

# ==================================================
# SOLVE
# ==================================================

m.optimize()

# ==================================================
# EXTRACT ROUTE
# ==================================================

if m.status == GRB.OPTIMAL:

    print("Objective:", m.objVal)

    route = [start]
    current = start

    while current != end:

        found = False

        for j in nodes:

            if current == j:
                continue

            if (current, j) in x and x[current, j].X > 0.5:

                route.append(j)
                current = j
                found = True
                break

        if not found:
            break

    print("Route:", route)

    total_distance = sum(
        dist[route[i], route[i + 1]]
        for i in range(len(route) - 1)
    )

    print("Distance:", round(total_distance, 2))

# ==================================================
# VISUALIZATION
# ==================================================

    plt.figure(figsize=(8, 6))

    # nodes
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
            size = 100 + 600 * (scores[node] / max_score)

        plt.scatter(px, py, c=color, s=size)

        # plt.text(
        #     px + 0.1,
        #     py + 0.1,
        #     f"{node}\nscore={scores[node]}"
        # )

    # route
    for i in range(len(route) - 1):

        n1 = route[i]
        n2 = route[i + 1]

        x1, y1 = vertices[n1]
        x2, y2 = vertices[n2]

        plt.plot(
            [x1, x2],
            [y1, y2],
            color="red",
            linewidth=3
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
        f"Score = {m.objVal:.0f}, "
        f"Distance = {total_distance:.2f}"
    )

    plt.grid(True)
    plt.axis("equal")
    plt.show()