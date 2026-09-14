# ============================================================
# ORIENTEERING + GRASP + GNN NODE PRUNING
# ============================================================

import os
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv


# ============================================================
# INSTANCE LOADING
# ============================================================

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


# ============================================================
# DISTANCES
# ============================================================

def build_distance_matrix(vertices):

    n = len(vertices)

    dist = [[0] * n for _ in range(n)]

    for i in range(n):

        x1, y1 = vertices[i]

        for j in range(n):

            x2, y2 = vertices[j]

            dist[i][j] = math.hypot(
                x1 - x2,
                y1 - y2
            )

    return dist


# ============================================================
# ROUTE EVALUATION
# ============================================================

def route_length(route, dist):

    return sum(
        dist[route[i]][route[i + 1]]
        for i in range(len(route) - 1)
    )


def route_score(route, scores):

    return sum(scores[i] for i in route)


# ============================================================
# GRASP CONSTRUCTION
# ============================================================

def construct_solution(
    scores,
    dist,
    start,
    end,
    budget,
    alpha=0.3
):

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

    return route


# ============================================================
# LOCAL SEARCH
# ============================================================

def local_search(
    route,
    scores,
    dist,
    budget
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

                if route_length(candidate, dist) <= budget:

                    if route_score(candidate, scores) > route_score(route, scores):

                        route = candidate
                        improved = True

                        break

            if improved:
                break

    return route


# ============================================================
# GRASP
# ============================================================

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

        score = route_score(
            route,
            scores
        )

        if score > best_score:

            best_score = score
            best_route = route

    return best_route, best_score


# ============================================================
# ELITE LABEL GENERATION
# ============================================================

def generate_labels(
    vertices,
    scores,
    start,
    end,
    budget,
    grasp_runs=200,
    elite_fraction=0.10
):

    solutions = []

    for _ in range(grasp_runs):

        route, score = grasp_orienteering(
            vertices,
            scores,
            start,
            end,
            budget,
            iterations=20
        )

        solutions.append(
            (score, route)
        )

    solutions.sort(
        key=lambda x: x[0],
        reverse=True
    )

    elite_size = max(
        1,
        int(
            elite_fraction *
            len(solutions)
        )
    )

    elite = solutions[:elite_size]

    best_score = elite[0][0]

    labels = [
        0.0
        for _ in range(len(scores))
    ]

    for score, route in elite:

        weight = score / best_score

        for node in route:
            labels[node] += weight

    max_label = max(labels)

    if max_label > 0:

        labels = [
            value / max_label
            for value in labels
        ]

    return labels


# ============================================================
# GRAPH CREATION
# ============================================================

def create_graph(
    vertices,
    scores,
    start,
    end
):

    n = len(vertices)

    dist = build_distance_matrix(vertices)

    node_features = []

    for i in range(n):

        x, y = vertices[i]

        node_features.append([
            x,
            y,
            scores[i],
            dist[start][i],
            dist[end][i],
            int(i == start),
            int(i == end)
        ])

    edge_index = []

    for i in range(n):
        for j in range(n):

            if i != j:

                edge_index.append(
                    [i, j]
                )

    edge_index = torch.tensor(
        edge_index,
        dtype=torch.long
    ).t().contiguous()

    x = torch.tensor(
        node_features,
        dtype=torch.float
    )

    return Data(
        x=x,
        edge_index=edge_index
    )


# ============================================================
# TRAINING DATASET
# ============================================================

graphs = []

for filename in os.listdir("train/instances"):

    path = os.path.join(
        "train/instances",
        filename
    )

    vertices, scores, start, end, budget = load_instance(path)

    graph = create_graph(
        vertices,
        scores,
        start,
        end
    )

    labels = generate_labels(
        vertices,
        scores,
        start,
        end,
        budget,
        grasp_runs=200,
        elite_fraction=0.10
    )

    graph.y = torch.tensor(
        labels,
        dtype=torch.float
    )

    graphs.append(graph)

loader = DataLoader(
    graphs,
    batch_size=8,
    shuffle=True
)


# ============================================================
# GNN
# ============================================================

class NodePruningGNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = SAGEConv(7, 64)

        self.conv2 = SAGEConv(
            64,
            64
        )

        self.lin = nn.Linear(
            64,
            1
        )

    def forward(self, data):

        x = self.conv1(
            data.x,
            data.edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            data.edge_index
        )

        x = F.relu(x)

        x = self.lin(x)

        return x.squeeze(-1)


model = NodePruningGNN()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

loss_fn = nn.MSELoss()


# ============================================================
# TRAINING
# ============================================================

epochs = 100

for epoch in range(epochs):

    model.train()

    epoch_loss = 0

    for batch in loader:

        optimizer.zero_grad()

        pred = torch.sigmoid(
            model(batch)
        )

        loss = loss_fn(
            pred,
            batch.y
        )

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    print(
        f"Epoch {epoch+1:3d} | "
        f"Loss = {epoch_loss:.5f}"
    )

torch.save(
    model.state_dict(),
    "node_pruning_gnn.pt"
)

print("\nModel saved to node_pruning_gnn.pt")


# ============================================================
# INFERENCE / NODE PRUNING
# ============================================================

vertices, scores, start, end, budget = load_instance(
    "train/instances/train_seed10.txt"
)

graph = create_graph(
    vertices,
    scores,
    start,
    end
)

model.eval()

with torch.no_grad():

    importance = torch.sigmoid(
        model(graph)
    )

n = len(scores)

keep_ratio = 0.50

k = int(
    keep_ratio * n
)

top_nodes = torch.topk(
    importance,
    k
).indices.tolist()

top_nodes.extend([start, end])

keep_nodes = sorted(
    list(set(top_nodes))
)

print("\nNodes kept:")
print(keep_nodes)

print("\nNode probabilities:")

for node in keep_nodes:

    print(
        node,
        round(
            importance[node].item(),
            4
        )
    )