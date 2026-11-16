# first_significant_peak_update_v1
"""Checkpoint inference, endpoint-aware pruning and shared weighted-chord diagnostics."""
from __future__ import annotations
import math
from math import floor
from orienteering.model.graphs import EDGE_FEATURE_NAMES, FEATURE_NAMES, graph_representation, node_feature_names
from orienteering.model.node_features import feature_config
from typing import TYPE_CHECKING
from orienteering.instances.data import Instance

def chord_weights(thresholds, weighting=None):
    w = weighting or {}
    function = w.get('function', 'power')
    strength = w.get('strength', 1.0) if w.get('enabled', True) else 0.0
    exponent = w.get('exponent', 1.0)
    if len(thresholds) < 2 or thresholds[-1] == thresholds[0]:
        return [1.0] * len(thresholds)
    result = []
    for t in thresholds:
        f = 1.0 - (t - thresholds[0]) / (thresholds[-1] - thresholds[0])
        emphasis = f if function == 'linear' else f ** exponent if function == 'power' else math.exp(exponent * (f - 1.0)) * -math.expm1(-exponent * f) / -math.expm1(-exponent)
        result.append(1.0 + strength * emphasis)
    return result

# independent_side_prominence_v1
# adjacent_peak_relative_v1
def chord_analysis(thresholds, values, weighting=None):
    """Select the first peak using peak-relative drops to adjacent-peak valleys.

    Left/right fractions use the candidate peak's own weighted height. Valleys
    are bounded by immediate neighboring local peaks, regardless of height.
    Outermost sides use the curve boundary. Height filtering remains global.
    """
    import math
    options = weighting or {}
    selection = options.get('peak_selection', 'first_significant')
    height_fraction = options.get('min_peak_height_fraction', 0.5)
    legacy_fraction = options.get('min_peak_prominence_fraction', 0.1)
    left_fraction = options.get('min_left_peak_prominence_fraction', legacy_fraction)
    right_fraction = options.get('min_right_peak_prominence_fraction', legacy_fraction)
    weights = chord_weights(thresholds, options)
    n = len(thresholds)
    xs = thresholds[-1] - thresholds[0]
    ys = values[-1] - values[0]
    distances = [0.0] * n
    if n >= 3 and xs > 0 and ys > 0:
        distances = [abs((v-values[0])/ys - (t-thresholds[0])/xs)/math.sqrt(2.0)*w for t,v,w in zip(thresholds,values,weights)]
    maximum = max(distances, default=0.0)
    tolerance = max(1e-14, maximum * 1e-10)
    peaks = []
    index = 1
    # First detect ALL local peaks, before height/prominence qualification.
    # Even a smaller, rejected peak must bound its neighbor's valley search.
    while index < n-1:
        end = index
        while end+1 < n and abs(distances[end+1]-distances[index]) <= tolerance:
            end += 1
        height = distances[index]
        if end < n-1 and height > distances[index-1]+tolerance and height > distances[end+1]+tolerance and height > 1e-12:
            peaks.append({'index': index, 'plateau_end_index': end,
                          'threshold': thresholds[index], 'height': height})
        index = end+1
    valleys = []
    for previous, following in zip(peaks, peaks[1:]):
        start = previous['plateau_end_index']
        stop = following['index']
        valley_index = min(range(start, stop+1), key=lambda i: distances[i])
        valleys.append({'left_peak_index': previous['index'],
                        'right_peak_index': following['index'],
                        'index': valley_index, 'threshold': thresholds[valley_index],
                        'height': distances[valley_index]})
    for position, peak in enumerate(peaks):
        height = peak['height']
        if position:
            left_index = valleys[position-1]['index']
        else:
            left_index = min(range(0, peak['index']+1), key=lambda i: distances[i])
        if position+1 < len(peaks):
            right_index = valleys[position]['index']
        else:
            right_index = min(range(peak['plateau_end_index'], n), key=lambda i: distances[i])
        left_min = distances[left_index]
        right_min = distances[right_index]
        left_prominence = max(0.0, height-left_min)
        right_prominence = max(0.0, height-right_min)
        left_relative = left_prominence/height
        right_relative = right_prominence/height
        passes_height = height >= height_fraction*maximum
        passes_left = left_relative >= left_fraction
        passes_right = right_relative >= right_fraction
        peak.update({
            'left_neighbor_peak_index': peaks[position-1]['index'] if position else None,
            'right_neighbor_peak_index': peaks[position+1]['index'] if position+1 < len(peaks) else None,
            'left_valley_index': left_index, 'right_valley_index': right_index,
            'left_valley_threshold': thresholds[left_index], 'right_valley_threshold': thresholds[right_index],
            'left_minimum': left_min, 'right_minimum': right_min,
            'left_prominence': left_prominence, 'right_prominence': right_prominence,
            'left_relative_prominence': left_relative, 'right_relative_prominence': right_relative,
            'prominence': min(left_prominence, right_prominence),
            'relative_prominence': min(left_relative, right_relative),
            'passes_height': passes_height, 'passes_left_prominence': passes_left,
            'passes_right_prominence': passes_right,
            'qualifies': passes_height and passes_left and passes_right,
        })
    selected = None
    if maximum > 1e-12 and n >= 3:
        if selection == 'global_max':
            selected = max(range(1,n-1), key=lambda i: distances[i])
        else:
            selected = next((peak['index'] for peak in peaks if peak['qualifies']), None)
    return {
        'distances': distances, 'elbow_index': selected,
        'selected_threshold': thresholds[selected] if selected is not None else 0.0,
        'peak_selection': selection, 'min_peak_height_fraction': height_fraction,
        'min_peak_prominence_fraction': legacy_fraction,
        'min_left_peak_prominence_fraction': left_fraction,
        'min_right_peak_prominence_fraction': right_fraction,
        'prominence_basis': 'candidate_peak_height',
        'valley_search': 'immediate_neighboring_local_peaks; outer_sides_to_boundary',
        'peak_rule_version': 'adjacent_peak_relative_v1',
        'peaks': peaks, 'valleys': valleys,
        'selection_reason': 'selected_peak' if selected is not None else 'no_significant_peak_no_pruning',
    }


def pruning_curve(probabilities, source, sink, weighting=None, thresholds=None):
    scores = {int(n): v for (n, v) in probabilities.items()}
    candidates = {n: v for (n, v) in scores.items() if n not in {source, sink}}
    if thresholds is None:
        thresholds = sorted({0.0, 1.0, *(math.nextafter(v, 1.0) for v in candidates.values())})
    values = [100.0 * sum((v < t for v in candidates.values())) / len(scores) for t in thresholds]
    return {
        'thresholds': thresholds,
        'pruned_percentages': values,
        **(chord_analysis(thresholds, values, weighting)),
    }
if TYPE_CHECKING:
    from orienteering.model.network import GraphAttentionNetwork

def load_gat_model(model_path: str, gat_settings: dict) -> GraphAttentionNetwork:
    """Load and validate a trained GAT model before per-instance timing starts."""
    import torch
    from orienteering.model.network import GraphAttentionNetwork
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model_metadata = checkpoint['metadata']
    configured_features = feature_config(gat_settings.get('features'))
    saved_features = feature_config(model_metadata.get('feature_settings'))
    if configured_features != saved_features:
        raise ValueError('Checkpoint feature settings differ. Restore matching settings or retrain.')
    feature_names = node_feature_names(saved_features)
    from orienteering.core.artifacts import SCHEMA_VERSION
    if model_metadata.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Legacy checkpoint: retrain.')
    if model_metadata.get('feature_names') != feature_names or model_metadata.get('edge_feature_names') != EDGE_FEATURE_NAMES:
        raise ValueError('Incompatible feature schema.')
    model = GraphAttentionNetwork(
        input_channels=len(feature_names),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=gat_settings['hidden_channels'],
        heads=gat_settings.get('heads', 4),
        dropout=gat_settings['dropout'],
        negative_slope=gat_settings['negative_slope'],
        max_node_count=model_metadata.get('max_node_count', 100),
    )
    model_architecture = {
        'hidden_channels': model_metadata['hidden_channels'],
        'heads': model_metadata.get('heads', 4),
        'num_layers': model_metadata.get('num_layers', 2),
        'dropout': model_metadata.get('dropout', 0.0),
        'negative_slope': model_metadata.get('negative_slope', 0.2),
    }
    configured_architecture = {
        'hidden_channels': gat_settings['hidden_channels'],
        'heads': gat_settings.get('heads', 4),
        'num_layers': gat_settings.get('num_layers', 2),
        'dropout': gat_settings['dropout'],
        'negative_slope': gat_settings['negative_slope'],
    }
    if model_architecture != configured_architecture:
        raise ValueError('GAT-indstillingerne passer ikke til den gemte model.')
    model.load_state_dict(checkpoint['state_dict'])
    model.feature_settings = saved_features
    model.map_size = model_metadata['map_size']
    model.artifact_provenance = model_metadata.get('artifact_provenance')
    model.training_settings_fingerprint = model_metadata.get('training_settings_fingerprint')
    model.eval()
    return model

def predict_relevance(instance: Instance, model: GraphAttentionNetwork, map_size: float) -> dict[int, float]:
    """Use a preloaded model to estimate each node's relevance."""
    import torch
    if not math.isclose(map_size, model.map_size, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError('Inference scale differs from training.')
    graph = graph_representation(instance, [], map_size=map_size, max_node_count=model.max_node_count,
                                 feature_settings=getattr(model, 'feature_settings', None))
    features = torch.tensor(graph['features'], dtype=torch.float32)
    edge_index = torch.tensor(graph['edges'], dtype=torch.long).t().contiguous()
    edge_features = torch.tensor(graph['edge_features'], dtype=torch.float32)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(features, edge_index, edge_features))
    return {node: float(probabilities[index].item()) for (index, node) in enumerate(graph['node_ids'])}

def select_elbow_threshold(instance: Instance, probabilities: dict[int, float], weighting: dict | None=None) -> float:
    """Select a pruning threshold using weighted distance to the chord."""
    return pruning_curve(probabilities, instance.source, instance.sink, weighting)['selected_threshold']

def prune_vertices(instance: Instance, probabilities: dict[int, float], k_percentage: float | None=None, *, method: str='percentage', importance_threshold: float | None=None, elbow_weighting: dict | None=None) -> tuple[Instance, set[int]]:
    """Prune by percentage, threshold, or weighted chord-distance elbow."""
    candidates = [node for node in instance.vertices if node not in {instance.source, instance.sink}]
    if method == 'percentage':
        removable_nodes = sorted(candidates, key=lambda node: (probabilities[node], node))
        removal_count = floor(len(instance.vertices) * k_percentage / 100)
        removed_nodes = set(removable_nodes[:removal_count])
    elif method == 'threshold':
        removed_nodes = {node for node in candidates if probabilities[node] < importance_threshold}
    else:
        elbow_threshold = select_elbow_threshold(instance, probabilities, elbow_weighting)
        removed_nodes = {node for node in candidates if probabilities[node] < elbow_threshold}
    retained_nodes = set(instance.vertices) - removed_nodes
    reduced_instance = Instance(
        vertices={node: coordinates for node, coordinates in instance.vertices.items() if node in retained_nodes},
        scores={node: score for node, score in instance.scores.items() if node in retained_nodes},
        sink=instance.sink,
        source=instance.source,
        budget=instance.budget,
    )
    return (reduced_instance, removed_nodes)
