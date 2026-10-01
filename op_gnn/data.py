"""Graph construction and solution-label loading for Orienteering instances."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from torch_geometric.data import Data
from torch.utils.data import Dataset

from problem import Instance, load_instance

LabelSource = Literal["exact", "grasp", "prefer_exact"]

NODE_FEATURE_NAMES = (
    "prize",
    "distance_from_start",
    "distance_to_end",
    "average_distance_to_other_nodes",
    "minimum_distance_to_another_node",
    "maximum_distance_to_another_node",
)
EDGE_FEATURE_NAMES = ("distance", "normalized_distance")
GLOBAL_FEATURE_NAMES = ("route_budget", "number_of_nodes")


@dataclass(frozen=True)
class LabeledInstance:
    """One OP instance and the node IDs selected by its solution."""

    instance: Instance
    visited_nodes: tuple[int, ...]
    label_source: Literal["exact", "grasp"]


def _validate_instance(instance: Instance) -> list[int]:
    node_ids = list(instance.vertices)
    if len(node_ids) < 2:
        raise ValueError("An Orienteering instance must contain at least two nodes")
    if instance.source not in instance.vertices or instance.sink not in instance.vertices:
        raise ValueError("The source and sink must be present in instance.vertices")
    if set(instance.scores) != set(instance.vertices):
        raise ValueError("Instance scores and coordinates must have identical node IDs")
    values = [instance.budget, *instance.scores.values()]
    values.extend(coordinate for point in instance.vertices.values() for coordinate in point)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Instance features and budget must be finite")
    if instance.budget < 0:
        raise ValueError("The route budget cannot be negative")
    return node_ids


def build_graph(instance: Instance, visited_nodes: Sequence[int] | None = None) -> Data:
    """Convert an OP instance to a complete directed PyG graph.

    Graph node positions follow ``instance.vertices`` iteration order; ``node_ids``
    maps those positions back to the original problem IDs.
    """
    node_ids = _validate_instance(instance)
    distances = {
        (first, second): math.dist(instance.vertices[first], instance.vertices[second])
        for first in node_ids
        for second in node_ids
        if first != second
    }
    max_distance = max(distances.values(), default=0.0)
    position = {node_id: index for index, node_id in enumerate(node_ids)}

    features: list[list[float]] = []
    for node_id in node_ids:
        other_distances = [distances[node_id, other] for other in node_ids if other != node_id]
        features.append(
            [
                instance.scores[node_id],
                distances.get((instance.source, node_id), 0.0),
                distances.get((node_id, instance.sink), 0.0),
                sum(other_distances) / len(other_distances),
                min(other_distances),
                max(other_distances),
            ]
        )

    edges = list(distances)
    edge_index = torch.tensor(
        [[position[first] for first, _ in edges], [position[second] for _, second in edges]],
        dtype=torch.long,
    )
    edge_attr = torch.tensor(
        [
            [
                distance,
                distance / max_distance if max_distance > 0 else 0.0,
            ]
            for distance in distances.values()
        ],
        dtype=torch.float,
    )
    graph = Data(
        x=torch.tensor(features, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_ids=torch.tensor(node_ids, dtype=torch.long),
        global_features=torch.tensor(
            [[instance.budget, float(len(node_ids))]], dtype=torch.float
        ),
    )

    if visited_nodes is not None:
        visited = set(visited_nodes)
        unknown_nodes = visited - set(node_ids)
        if unknown_nodes:
            raise ValueError(f"Solution contains unknown node IDs: {sorted(unknown_nodes)}")
        if instance.source not in visited or instance.sink not in visited:
            raise ValueError("A solution label must include both mandatory endpoints")
        graph.y = torch.tensor(
            [float(node_id in visited) for node_id in node_ids], dtype=torch.float
        )
    return graph


class OrienteeringDataset(Dataset[Data]):
    """PyTorch dataset of labeled PyG graphs."""

    def __init__(self, examples: Sequence[LabeledInstance]) -> None:
        if not examples:
            raise ValueError("The dataset must contain at least one labeled instance")
        self.graphs = [
            build_graph(example.instance, example.visited_nodes) for example in examples
        ]

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> Data:
        return self.graphs[index]


def _load_solution(
    value: Any,
    manifest_directory: Path,
    instance: Instance,
    label_source: Literal["exact", "grasp"],
) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        solution_path = manifest_directory / value
        value = json.loads(solution_path.read_text(encoding="utf-8"))
    if isinstance(value, Mapping):
        candidates = ("route", "visited_nodes", "visited_vertices")
        node_list = next((value[key] for key in candidates if key in value), None)
        if node_list is None:
            raise ValueError(f"{label_source} solution must contain a route or visited nodes")
    else:
        node_list = value
    if not isinstance(node_list, list) or not all(
        isinstance(node, int) and not isinstance(node, bool) for node in node_list
    ):
        raise ValueError(f"{label_source} solution nodes must be a JSON array of integers")
    if len(node_list) != len(set(node_list)):
        raise ValueError(f"{label_source} solution must not visit a node more than once")
    known_nodes = set(instance.vertices)
    if not set(node_list) <= known_nodes:
        raise ValueError(f"{label_source} solution contains unknown node IDs")
    if instance.source not in node_list or instance.sink not in node_list:
        raise ValueError(f"{label_source} solution must include source and sink")
    return tuple(node_list)


def load_labeled_instances(
    manifest_path: str | Path,
    label_source: LabelSource = "prefer_exact",
    allow_grasp_fallback: bool = True,
) -> list[LabeledInstance]:
    """Load instance/solution records from a JSON manifest.

    ``prefer_exact`` uses exact labels whenever present and optionally falls
    back to GRASP labels for records without an exact solution.
    """
    if label_source not in {"exact", "grasp", "prefer_exact"}:
        raise ValueError(f"Unsupported label source: {label_source}")
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = manifest.get("instances") if isinstance(manifest, dict) else manifest
    if not isinstance(records, list) or not records:
        raise ValueError("The manifest must contain a non-empty 'instances' array")

    examples: list[LabeledInstance] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("instance"), str):
            raise ValueError(f"Manifest record {index} must name an instance file")
        instance_path = path.parent / record["instance"]
        instance = load_instance(instance_path)
        if label_source == "exact":
            selected = _load_solution(
                record.get("exact_solution"), path.parent, instance, "exact"
            )
            selected_source: Literal["exact", "grasp"] = "exact"
        elif label_source == "grasp":
            selected = _load_solution(
                record.get("grasp_solution"), path.parent, instance, "grasp"
            )
            selected_source = "grasp"
        else:
            exact = _load_solution(
                record.get("exact_solution"), path.parent, instance, "exact"
            )
            if exact is not None:
                selected, selected_source = exact, "exact"
            elif allow_grasp_fallback:
                selected = _load_solution(
                    record.get("grasp_solution"), path.parent, instance, "grasp"
                )
                selected_source = "grasp"
            else:
                selected, selected_source = None, "exact"

        if selected is None:
            raise ValueError(
                f"Manifest record {index} ({record['instance']}) has no "
                f"{selected_source} solution label"
            )
        examples.append(LabeledInstance(instance, selected, selected_source))
    return examples
