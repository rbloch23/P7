
# first_significant_peak_update_v1
"""Checkpoint inference, endpoint-aware pruning and shared signed-chord diagnostics."""
from __future__ import annotations
import math
from math import floor
from orienteering.model.graphs import EDGE_FEATURE_NAMES, FEATURE_NAMES, graph_representation, node_feature_names
from orienteering.model.node_features import feature_config
from typing import TYPE_CHECKING
from orienteering.instances.data import Instance

# independent_side_prominence_v1
# adjacent_peak_relative_v1
def chord_analysis(thresholds, values, peak_options=None, search_limit_index=None):
    """Select the first peak using peak-relative drops to adjacent-peak valleys.

    Left/right fractions use the candidate peak's own signed height. Valleys
    are bounded by immediate neighboring local peaks, regardless of height.
    Outermost sides use the curve boundary.

    search_limit_index restricts which points may be selected (the last index
    whose threshold removes at most the pruning upper bound). The chord, the
    distances and the valley searches still use the whole curve. Height
    filtering compares against the highest point within the limit. If the
    curve is still rising at the limit with a positive distance, that point is
    a candidate peak too. None means the whole curve may be selected.
    """
    import math
    options = peak_options or {}
    selection = options.get('peak_selection', 'first_significant')
    height_fraction = options.get('min_peak_height_fraction', 0.5)
    legacy_fraction = options.get('min_peak_prominence_fraction', 0.1)
    left_fraction = options.get('min_left_peak_prominence_fraction', legacy_fraction)
    right_fraction = options.get('min_right_peak_prominence_fraction', legacy_fraction)
    n = len(thresholds)
    xs = thresholds[-1] - thresholds[0]
    ys = values[-1] - values[0]
    distances = [0.0] * n
    if n >= 3 and xs > 0 and ys > 0:
        distances = [((v-values[0])/ys - (t-thresholds[0])/xs)/math.sqrt(2.0) for t,v in zip(thresholds,values)]
    limit = n - 1 if search_limit_index is None else max(0, min(int(search_limit_index), n - 1))
    limit_binding = search_limit_index is not None and limit < n - 1
    maximum = max(distances[:limit + 1], default=0.0)
    tolerance = max(1e-14, max((abs(d) for d in distances), default=0.0) * 1e-10)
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
    # Candidate at the search limit: the curve is still rising there with a positive
    # distance, so the limit cuts off an ascent. It is not a local peak of the whole
    # curve, so it does not bound any other peak's valley search.
    boundary = None
    if limit_binding and limit >= 1 and distances[limit] > 1e-12 \
            and distances[limit] > distances[limit-1]+tolerance \
            and not any(p['index'] <= limit <= p['plateau_end_index'] for p in peaks):
        boundary = {'index': limit, 'plateau_end_index': limit,
                    'threshold': thresholds[limit], 'height': distances[limit]}
    valleys = []
    for previous, following in zip(peaks, peaks[1:]):
        start = previous['plateau_end_index']
        stop = following['index']
        valley_index = min(range(start, stop+1), key=lambda i: distances[i])
        valleys.append({'left_peak_index': previous['index'],
                        'right_peak_index': following['index'],
                        'index': valley_index, 'threshold': thresholds[valley_index],
                        'height': distances[valley_index]})
    def _measure(peak, left_index, right_index):
        height = peak['height']
        left_min = distances[left_index]
        right_min = distances[right_index]
        left_prominence = max(0.0, height-left_min)
        right_prominence = max(0.0, height-right_min)
        left_relative = left_prominence/height
        right_relative = right_prominence/height
        within_limit = peak['index'] <= limit
        passes_height = height >= height_fraction*maximum
        passes_left = left_relative >= left_fraction
        passes_right = right_relative >= right_fraction
        peak.update({
            'left_valley_index': left_index, 'right_valley_index': right_index,
            'left_valley_threshold': thresholds[left_index], 'right_valley_threshold': thresholds[right_index],
            'left_minimum': left_min, 'right_minimum': right_min,
            'left_prominence': left_prominence, 'right_prominence': right_prominence,
            'left_relative_prominence': left_relative, 'right_relative_prominence': right_relative,
            'prominence': min(left_prominence, right_prominence),
            'relative_prominence': min(left_relative, right_relative),
            'passes_height': passes_height, 'passes_left_prominence': passes_left,
            'passes_right_prominence': passes_right,
            'within_search_limit': within_limit,
            'qualifies': within_limit and passes_height and passes_left and passes_right,
        })
    for position, peak in enumerate(peaks):
        if position:
            left_index = valleys[position-1]['index']
        else:
            left_index = min(range(0, peak['index']+1), key=lambda i: distances[i])
        if position+1 < len(peaks):
            right_index = valleys[position]['index']
        else:
            right_index = min(range(peak['plateau_end_index'], n), key=lambda i: distances[i])
        peak['left_neighbor_peak_index'] = peaks[position-1]['index'] if position else None
        peak['right_neighbor_peak_index'] = peaks[position+1]['index'] if position+1 < len(peaks) else None
        peak['boundary_candidate'] = False
        _measure(peak, left_index, right_index)
    if boundary is not None:
        before = [p for p in peaks if p['index'] < limit]
        after = [p for p in peaks if p['index'] > limit]
        left_start = before[-1]['plateau_end_index'] if before else 0
        right_stop = after[0]['index'] if after else n-1
        boundary['left_neighbor_peak_index'] = before[-1]['index'] if before else None
        boundary['right_neighbor_peak_index'] = after[0]['index'] if after else None
        boundary['boundary_candidate'] = True
        _measure(boundary,
                 min(range(left_start, limit+1), key=lambda i: distances[i]),
                 min(range(limit, right_stop+1), key=lambda i: distances[i]))
        peaks = before + [boundary] + after
    selected = None
    if maximum > 1e-12 and n >= 3 and limit >= 1:
        if selection == 'global_max':
            selected = max(range(1, min(limit, n-2)+1), key=lambda i: distances[i])
            if distances[selected] <= 1e-12:
                selected = None
        else:
            selected = next((peak['index'] for peak in peaks if peak['qualifies']), None)
    if selected is not None:
        reason = 'selected_peak'
    elif limit_binding:
        reason = 'no_peak_within_upper_bound_no_pruning'
    else:
        reason = 'no_significant_peak_no_pruning'
    return {
        'distances': distances, 'elbow_index': selected,
        'selected_threshold': thresholds[selected] if selected is not None else 0.0,
        'peak_selection': selection, 'min_peak_height_fraction': height_fraction,
        'min_peak_prominence_fraction': legacy_fraction,
        'min_left_peak_prominence_fraction': left_fraction,
        'min_right_peak_prominence_fraction': right_fraction,
        'prominence_basis': 'candidate_peak_height',
        'valley_search': 'immediate_neighboring_local_peaks; outer_sides_to_boundary',
        'peak_rule_version': 'signed_adjacent_peak_relative_v1',
        'distance_convention': 'signed_normalized_perpendicular; above_positive_below_negative',
        'peaks': peaks, 'valleys': valleys,
        'search_limit_index': limit if search_limit_index is not None else None,
        'search_limit_threshold': thresholds[limit] if search_limit_index is not None and n else None,
        'search_limit_binding': limit_binding,
        'height_reference': 'highest_point_within_search_limit',
        'selection_reason': reason,
    }


def pruning_curve(probabilities, source, sink, peak_options=None, thresholds=None, max_removed=None):
    """Pruned-percentage curve and its peak analysis.

    max_removed: the pruning upper bound in nodes. Only thresholds that remove at
    most this many nodes may be selected; None searches the whole curve.
    """
    scores = {int(n): v for (n, v) in probabilities.items()}
    candidates = {n: v for (n, v) in scores.items() if n not in {source, sink}}
    if thresholds is None:
        thresholds = sorted({0.0, 1.0, *(math.nextafter(v, 1.0) for v in candidates.values())})
    counts = [sum((v < t for v in candidates.values())) for t in thresholds]
    values = [100.0 * c / len(scores) for c in counts]
    limit_index = None
    if max_removed is not None:
        within = [i for i, c in enumerate(counts) if c <= max_removed]
        limit_index = within[-1] if within else 0
    return {
        'thresholds': thresholds,
        'pruned_percentages': values,
        'max_removed_nodes': max_removed,
        **(chord_analysis(thresholds, values, peak_options, limit_index)),
    }
if TYPE_CHECKING:
    from orienteering.model.network import GraphAttentionNetwork

def load_gat_model(model_path: str, gat_settings: dict) -> GraphAttentionNetwork:
    """Load and validate a trained GAT model before per-instance timing starts."""
    import torch
    from orienteering.model.network import GraphAttentionNetwork
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    model_metadata = checkpoint['metadata']
    saved_features = feature_config(model_metadata.get('feature_settings'))
    feature_names = node_feature_names(saved_features)
    from orienteering.core.artifacts import SCHEMA_VERSION
    if model_metadata.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Legacy checkpoint: retrain.')
    if model_metadata.get('feature_names') != feature_names or model_metadata.get('edge_feature_names') != EDGE_FEATURE_NAMES:
        raise ValueError('Incompatible feature schema.')
    model = GraphAttentionNetwork(
        input_channels=len(feature_names),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=model_metadata['hidden_channels'],
        heads=model_metadata.get('heads',4),
        dropout=model_metadata.get('dropout',0.0),
        negative_slope=model_metadata.get('negative_slope',0.2),
        max_node_count=model_metadata.get('max_node_count', 100),
    )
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

def select_elbow_threshold(instance: Instance, probabilities: dict[int, float], peak_options: dict | None=None,
                           max_removed: int | None=None) -> float:
    """Select a pruning threshold using signed distance to the chord.

    Peaks removing more than max_removed nodes are not eligible; if none
    qualifies within that range the threshold is 0.0 (no pruning).
    """
    return pruning_curve(probabilities, instance.source, instance.sink, peak_options,
                         max_removed=max_removed)['selected_threshold']


def upper_bound_max_removed(limit: dict) -> int | None:
    """The node cap that limits the peak search, or None when the bound is disabled."""
    return limit['maximum_removed_nodes'] if limit.get('enabled') else None

def prune_vertices(instance: Instance, probabilities: dict[int, float], k_percentage: float | None=None, *, method: str='percentage', importance_threshold: float | None=None, peak_options: dict | None=None, upper_bound: dict | None=None, map_size: float=100.0) -> tuple[Instance, set[int]]:
    """Prune by percentage, threshold, or signed chord-distance elbow."""
    candidates = [node for node in instance.vertices if node not in {instance.source, instance.sink}]
    from orienteering.model.pruning_limit import pruning_limit
    limit = pruning_limit(len(instance.vertices), instance.budget, map_size, upper_bound,
                          len({instance.source, instance.sink}))
    if method == 'percentage':
        removable_nodes = sorted(candidates, key=lambda node: (probabilities[node], node))
        removal_count = floor(len(instance.vertices) * k_percentage / 100)
        removed_nodes = set(removable_nodes[:removal_count])
    elif method == 'threshold':
        removed_nodes = {node for node in candidates if probabilities[node] < importance_threshold}
    elif method == 'elbow':
        elbow_threshold = select_elbow_threshold(instance, probabilities, peak_options,
                                                 max_removed=upper_bound_max_removed(limit))
        removed_nodes = {node for node in candidates if probabilities[node] < elbow_threshold}
    else:
        raise ValueError('Pruning method must be percentage, threshold or elbow.')
    # Hard cap for percentage/threshold methods; already satisfied by the elbow search.
    removed_nodes = set(sorted(removed_nodes, key=lambda node: (probabilities[node], node))[
                        :limit['maximum_removed_nodes']])
    retained_nodes = set(instance.vertices) - removed_nodes
    reduced_instance = Instance(
        vertices={node: coordinates for node, coordinates in instance.vertices.items() if node in retained_nodes},
        scores={node: score for node, score in instance.scores.items() if node in retained_nodes},
        sink=instance.sink,
        source=instance.source,
        budget=instance.budget,
    )
    return (reduced_instance, removed_nodes)

