"""Optional, label-free spatial reward context and budget feasibility features."""
import math

DEFAULT_SCALES = [0.05, 0.15, 0.30]


def feature_config(raw=None):
    raw = {} if raw is None else raw
    if not isinstance(raw, dict) or set(raw) - {'neighbour_reward', 'budget_slack'}:
        raise ValueError('features accepts neighbour_reward and budget_slack only.')
    reward = raw.get('neighbour_reward', {})
    slack = raw.get('budget_slack', {})
    if not isinstance(reward, dict) or set(reward) - {'enabled', 'scales'}:
        raise ValueError('neighbour_reward accepts enabled and scales only.')
    if not isinstance(slack, dict) or set(slack) - {'enabled'}:
        raise ValueError('budget_slack accepts enabled only.')
    enabled, use_slack = reward.get('enabled', False), slack.get('enabled', False)
    if not isinstance(enabled, bool) or not isinstance(use_slack, bool):
        raise ValueError('Feature enabled settings must be true or false.')
    scales = reward.get('scales', DEFAULT_SCALES)
    if not isinstance(scales, (list, tuple)) or (enabled and not scales):
        raise ValueError('Neighbour reward scales must be a nonempty list.')
    if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError('Neighbour reward scales must be finite positive numbers.')
    scales = sorted(set(float(s) for s in scales))
    return {'neighbour_reward': {'enabled': enabled, 'scales': scales if enabled else []},
            'budget_slack': {'enabled': use_slack}}


def extra_feature_names(raw=None):
    config = feature_config(raw)
    names = ['neighbour_reward_sigma_' + repr(s) for s in config['neighbour_reward']['scales']]
    if config['budget_slack']['enabled']:
        names.append('budget_slack')
    return names


def extra_node_features(instance, node_ids, distances, map_size, raw=None):
    config = feature_config(raw)
    if not math.isfinite(map_size) or map_size <= 0:
        raise ValueError('map_size must be positive and finite.')
    if config['budget_slack']['enabled'] and (not math.isfinite(instance.budget) or instance.budget <= 0):
        raise ValueError('Budget slack requires a positive finite budget.')
    # Endpoints cannot contribute collectible reward, even in loaded instances.
    rewards = {j: max(0.0, instance.scores[j]) if j not in {instance.source, instance.sink} else 0.0
               for j in node_ids}
    maximum = max(rewards.values(), default=0.0)
    result = []
    for i in node_ids:
        values = []
        for sigma in config['neighbour_reward']['scales']:
            # Sum, not mean: preserves the collective value of a dense cluster.
            values.append(math.fsum((rewards[j] / maximum) *
                          math.exp(-0.5 * ((distances[i, j] / map_size) / sigma) ** 2)
                          for j in node_ids if j != i) if maximum > 0 else 0.0)
        if config['budget_slack']['enabled']:
            values.append((instance.budget - distances[instance.source, i] -
                           distances[i, instance.sink]) / instance.budget)
        result.append(values)
    return result
