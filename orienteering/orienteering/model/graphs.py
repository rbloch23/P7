"""Graph features, weighted labels and training-stage dataset assembly."""
from __future__ import annotations
from orienteering.core.paths import same_path
import math
from orienteering.instances.data import validate_route
from orienteering.instances.data import Instance
import json
from orienteering.core.config import configured_path
from orienteering.core.artifacts import (
    SCHEMA_VERSION,
    atomic_json,
    dataset_signature,
    file_fingerprint,
    require_complete,
    validate_solutions,
)
from orienteering.instances.data import load_input
from orienteering.core.config import _grasp_settings
FEATURE_NAMES = [
    'x_scaled',
    'y_scaled',
    'score_scaled',
    'is_source',
    'is_sink',
    'distance_from_source_scaled',
    'distance_to_sink_scaled',
    'mean_distance_scaled',
    'budget_scaled',
    'node_count_scaled',
]
EDGE_FEATURE_NAMES = ['distance_scaled']
from orienteering.model.node_features import feature_config, extra_feature_names, extra_node_features

def node_feature_names(raw=None):
    return FEATURE_NAMES + extra_feature_names(raw)

DEFAULT_GRASP_TAU = 50.0

def graph_representation(instance: Instance, route: list[int], map_size: float=100.0, max_node_count: int=100, feature_settings=None) -> dict:
    """Kod noder, fuldt rettede kanter og rute-medlemskab som superviserede data."""
    node_ids = list(instance.vertices)
    distances = {(source, target): math.dist(instance.vertices[source], instance.vertices[target]) for source in node_ids for target in node_ids}
    scale = map_size
    node_count = len(node_ids)
    max_score = max(instance.scores.values(), default=0.0)
    features = [[
        instance.vertices[node][0] / scale,
        instance.vertices[node][1] / scale,
        instance.scores[node] / max_score if max_score > 0 else 0.0,
        float(node == instance.source),
        float(node == instance.sink),
        distances[instance.source, node] / scale,
        distances[node, instance.sink] / scale,
        sum((distances[node, other] for other in node_ids if other != node)) / max(node_count - 1, 1) / scale,
        instance.budget / scale,
        node_count / max_node_count,
    ] for node in node_ids]
    feature_settings = feature_config(feature_settings)
    extras = extra_node_features(instance, node_ids, distances, map_size, feature_settings)
    features = [base + extra for base, extra in zip(features, extras)]
    edges = [[source_index, target_index] for source_index in range(len(node_ids)) for target_index in range(len(node_ids))]
    edge_features = [[distances[node_ids[source_index], node_ids[target_index]] / scale] for source_index, target_index in edges]
    route_nodes = set(route)
    labels = [float(node in route_nodes) for node in node_ids]
    return {
        'map_size': map_size,
        'graph_layout': 'complete_directed_row_major',
        'node_ids': node_ids,
        'features': features,
        'edges': edges,
        'edge_features': edge_features,
        'labels': labels,
        'feature_names': node_feature_names(feature_settings),
        'feature_settings': feature_settings,
        'edge_feature_names': EDGE_FEATURE_NAMES,
    }

def create_training_dataset(solved_instances: list[dict], training_source: str, k: int, map_size: float=100.0, tau: float=DEFAULT_GRASP_TAU, feature_settings=None) -> list[dict]:
    """Create one graph per instance with quality-weighted node labels."""
    prepared_solutions = []
    for solved in solved_instances:
        if training_source == 'exact':
            solutions = [solved['exact']]
        else:
            solutions = solved['grasp']['best_solutions'][:k]
        for solution in solutions:
            validate_route(solved['instance_object'], solution['route'], solution['score'])
        prepared_solutions.append((solved, solutions))
    max_node_count = max((len(solved['instance_object'].vertices) for solved, _ in prepared_solutions), default=1)
    examples = []
    for solved, solutions in prepared_solutions:
        if training_source == 'exact':
            solution_weights = [1.0]
        if training_source != 'exact':
            best_score = max((solution['score'] for solution in solutions))
            unnormalized_weights = [math.exp(-(best_score - solution['score']) / tau) for solution in solutions]
            total_weight = sum(unnormalized_weights)
            solution_weights = [weight / total_weight for weight in unnormalized_weights]
        instance = solved['instance_object']
        graph = graph_representation(instance, solutions[0]['route'], map_size, max_node_count, feature_settings)
        selected_routes = [set(solution['route']) for solution in solutions]
        graph['labels'] = [sum((weight for route, weight in zip(selected_routes, solution_weights) if node in route)) for node in instance.vertices]
        graph.pop('edges')
        examples.append({
            'instance_id': solved['instance_id'],
            'max_node_count': max_node_count,
            'solution_count': len(solutions),
            'source_scores': [solution['score'] for solution in solutions],
            'solution_weights': solution_weights,
            'tau': tau if training_source != 'exact' else None,
            'source_score': sum((solution['score'] for solution in solutions)) / len(solutions),
            'solution_ranks': list(range(1, len(solutions) + 1)),
            **(graph),
        })
    return examples

def _run_dataset_stage(settings, manifest, results_directory, dataset_path):
    records, scenarios = load_input(settings, 'train', 'training')
    by_id = {r['instance_id']: r for r in manifest['training']}
    for r in records:
        previous = by_id.get(r['instance_id'])
        if previous is None or not same_path(previous['path'], r['path']):
            raise ValueError('Training folder/filter includes unsolved files. Set solve.training.input to that source and run solve first.')
    rows = []
    for r in records:
        from orienteering.core.artifacts import solution_file
        path = solution_file(results_directory, 'training', r, settings)
        if not path.exists():
            raise ValueError('Missing training solver result: ' + r['instance_id'] + '. Run solve first.')
        rows.append(json.loads(path.read_text(encoding='utf-8')))
    require_complete([r['instance_id'] for r in records], rows, 'Training results')
    validate_solutions(rows, scenarios, manifest['training'], settings, 'training')
    source = settings['solver_selection']['training_source']
    from orienteering.solvers.methods import label_method, grasp_methods
    method = 'exact' if source == 'exact' else label_method(settings)
    eligible = []
    instances = dict(scenarios)
    for row in rows:
        if method in row:
            eligible.append({**row, 'instance_object': instances[row['instance_id']]})
        elif row.get('solver_outcomes', {}).get(method, {}).get('timed_out'):
            continue
        else:
            raise ValueError('Training labels unavailable for ' + row['instance_id'] + '. Run solve with the label solver enabled.')
    g = grasp_methods(settings, 'training')[label_method(settings)]
    if method != 'exact' and method != 'grasp':
        eligible = [{**row, 'grasp': row[method]} for row in eligible]
    examples = create_training_dataset(eligible, source, g['k'], settings['scenario']['map_size'], g['tau'], settings['gat'].get('features'))
    manifest['training_selection'] = records
    atomic_json(configured_path(settings['paths']['scenario_manifest']), manifest)
    atomic_json(dataset_path, examples)
    atomic_json(
        str(dataset_path) + '.meta.json',
        {
            'schema_version': SCHEMA_VERSION,
            'provenance': dataset_signature(settings, manifest),
            'sha256': file_fingerprint(dataset_path),
        },
    )
    return examples
