"""Konvertér løseres ruter til grafer og nodeetiketter for GAT-træning."""

import math

from main.setup.load_instance import Instance


FEATURE_NAMES = [
    "x_scaled",
    "y_scaled",
    "score_scaled",
    "is_source",
    "is_sink",
    "distance_from_source_scaled",
    "distance_to_sink_scaled",
    "mean_distance_scaled",
    "budget_scaled",
    "node_count_scaled",
]
EDGE_FEATURE_NAMES = ["distance_scaled"]


def graph_representation(
    instance: Instance,
    route: list[int],
    map_size: float = 100.0,
) -> dict:
    """Kod noder, fuldt rettede kanter og rute-medlemskab som superviserede data."""
    # Nodeindekserne følger instansens rækkefølge, så ruter kan mærkes korrekt.
    node_ids = list(instance.vertices)
    distances = {
        (source, target): math.dist(
            instance.vertices[source],
            instance.vertices[target],
        )
        for source in node_ids
        for target in node_ids
    }
    scale = max(map_size, 1e-12)
    node_count = len(node_ids)
    # Budget og antal noder kopieres til hver node, så modellen får grafkontekst.
    features = [
        [
            instance.vertices[node][0] / scale,
            instance.vertices[node][1] / scale,
            instance.scores[node] / 15.0,
            float(node == instance.source),
            float(node == instance.sink),
            distances[instance.source, node] / scale,
            distances[node, instance.sink] / scale,
            (
                sum(distances[node, other] for other in node_ids if other != node)
                / max(node_count - 1, 1)
                / scale
            ),
            instance.budget / scale,
            node_count / 100.0,
        ]
        for node in node_ids
    ]
    # Den komplette graf giver hvert lag adgang til alle andre knuder.
    edges = [
        [source_index, target_index]
        for source_index in range(len(node_ids))
        for target_index in range(len(node_ids))
    ]
    edge_features = [
        [distances[node_ids[source_index], node_ids[target_index]] / scale]
        for source_index, target_index in edges
    ]
    # En positiv etiket betyder, at løserens målrute faktisk besøger knuden.
    route_nodes = set(route)
    labels = [float(node in route_nodes) for node in node_ids]
    return {
        "node_ids": node_ids,
        "features": features,
        "edges": edges,
        "edge_features": edge_features,
        "labels": labels,
        "feature_names": FEATURE_NAMES,
        "edge_feature_names": EDGE_FEATURE_NAMES,
    }


def create_training_dataset(
    solved_instances: list[dict],
    training_source: str,
    k: int,
    map_size: float = 100.0,
) -> list[dict]:
    """Create one graph per instance, averaging node labels across selected routes."""
    examples = []
    for solved in solved_instances:
        if training_source == "exact":
            solutions = [solved["exact"]]
        else:
            solutions = solved["grasp"]["best_solutions"][:k]
        if not solutions:
            continue

        instance = solved["instance_object"]
        graph = graph_representation(
            instance,
            solutions[0]["route"],
            map_size,
        )
        selected_routes = [set(solution["route"]) for solution in solutions]
        selected_node_counts = {
            node: sum(node in route for route in selected_routes)
            for node in instance.vertices
        }
        graph["labels"] = [
            selected_node_counts[node] / len(solutions)
            for node in instance.vertices
        ]
        examples.append(
            {
                "instance_id": solved["instance_id"],
                "solution_count": len(solutions),
                "source_scores": [solution["score"] for solution in solutions],
                "source_score": sum(
                    solution["score"] for solution in solutions
                ) / len(solutions),
                "solution_ranks": list(range(1, len(solutions) + 1)),
                **graph,
            }
        )
    return examples
