"""A hard maximum on removed nodes, independent of the threshold proposal.

percentage: floor(N * value / 100).
nodes_per_tmax: floor(value * N / r), where r=budget/map_size.
N includes endpoints; both endpoints are always retained.
"""
import math


def validate_upper_bound(options=None):
    if options is None:
        return {'enabled': False, 'mode': 'percentage', 'value': 50.0}
    if not isinstance(options, dict) or set(options) - {'enabled', 'mode', 'value'}:
        raise ValueError('upper_bound accepts only enabled, mode and value.')
    enabled = options.get('enabled', False)
    mode = options.get('mode', 'percentage')
    value = options.get('value', 50.0 if mode == 'percentage' else 1.0)
    if not isinstance(enabled, bool):
        raise ValueError('upper_bound.enabled must be true or false.')
    if mode not in {'percentage', 'nodes_per_tmax'}:
        raise ValueError('upper_bound.mode must be percentage or nodes_per_tmax.')
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0:
        raise ValueError('upper_bound.value must be finite and nonnegative.')
    if mode == 'percentage' and value > 100:
        raise ValueError('Percentage upper bound must be between 0 and 100.')
    return {'enabled': enabled, 'mode': mode, 'value': float(value)}


def pruning_limit(node_count, budget, map_size, options=None, endpoint_count=2):
    options = validate_upper_bound(options)
    available = max(0, node_count - endpoint_count)
    if not options['enabled']:
        maximum = available
        ratio = None
    elif options['mode'] == 'percentage':
        maximum = min(available, math.floor(node_count * options['value'] / 100))
        ratio = None
    else:
        if not math.isfinite(map_size) or map_size <= 0 or not math.isfinite(budget) or budget <= 0:
            raise ValueError('nodes_per_tmax requires positive finite budget and map_size.')
        ratio = budget / map_size
        amount = options['value'] * node_count / ratio
        maximum = available if amount >= available else math.floor(amount)
    return {**options, 'maximum_removed_nodes': maximum,
            'maximum_removed_percentage': 100 * maximum / node_count if node_count else 0.0,
            'node_count': node_count, 'tmax_ratio': ratio}
