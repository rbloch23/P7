"""Konvertér løseres ruter til grafer og nodeetiketter for GAT-træning."""

from main.setup.load_instance import Instance


FEATURE_NAMES = [
    "x_scaled",
    "y_scaled",
    "score_scaled",
    "is_source",
    "is_sink",
]


def graph_representation(
    instance: Instance,
    route: list[int],
    map_size: float = 100.0,
) -> dict:
    """Kod noder, fuldt rettede kanter og rute-medlemskab som superviserede data."""
    # Nodeindekserne følger instansens rækkefølge, så ruter kan mærkes korrekt.
    node_ids = list(instance.vertices)
    # Koordinater og scorer skaleres til omtrent samme størrelsesorden for modellen.
    features = [
        [
            instance.vertices[node][0] / map_size,
            instance.vertices[node][1] / map_size,
            instance.scores[node] / 15.0,
            float(node == instance.source),
            float(node == instance.sink),
        ]
        for node in node_ids
    ]
    # Den komplette graf lader hvert attention-lag sammenligne alle nodepar.
    edges = [
        [source_index, target_index]
        for source_index in range(len(node_ids))
        for target_index in range(len(node_ids))
    ]
    # En positiv etiket betyder, at løserens målrute faktisk besøger knuden.
    route_nodes = set(route)
    labels = [float(node in route_nodes) for node in node_ids]
    return {
        "node_ids": node_ids,
        "features": features,
        "edges": edges,
        "labels": labels,
        "feature_names": FEATURE_NAMES,
    }


def create_training_dataset(
    solved_instances: list[dict],
    training_source: str,
    k: int,
    map_size: float = 100.0,
) -> list[dict]:
    """Opret ét grafeksempel for Exact eller hvert af GRASP-resultaternes K bedste."""
    # K GRASP-løsninger bliver separate superviserede grafer for samme instans.
    examples = []
    for solved in solved_instances:
        if training_source == "exact":
            solutions = [solved["exact"]]
        else:
            solutions = solved["grasp"]["best_solutions"][:k]
        instance = solved["instance_object"]
        for rank, solution in enumerate(solutions, start=1):
            examples.append(
                {
                    "instance_id": solved["instance_id"],
                    "solution_rank": rank,
                    "source_score": solution["score"],
                    **graph_representation(instance, solution["route"], map_size),
                }
            )
    return examples
