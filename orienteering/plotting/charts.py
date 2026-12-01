
# adjacent_peak_relative_v1
"""Consolidated plotting module with orange proven-optimal route highlighting."""
from __future__ import annotations
import math
from pathlib import Path
from statistics import mean, median
from orienteering.model.pruning import pruning_curve, chord_analysis
from orienteering.core.artifacts import atomic_json
from orienteering.core.runtime import gat_exact_end_to_end_runtime


def _plot_method_label(method):
    if method == 'gat_exact':
        return 'pexact'
    if method == 'grasp':
        return 'GRASP'
    if method.startswith('grasp_'):
        return 'GRASP' + method[len('grasp'):]
    return method


def _latex_escape(value):
    replacements = {
        '\\': r'\textbackslash{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
    }
    return ''.join(replacements.get(character, character) for character in str(value))


def _linear_quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _latex_number(value):
    if value is None or not isinstance(value, (int, float)) or isinstance(value, bool):
        return '--'
    if not math.isfinite(value):
        return '--'
    return f'{value:.3f}'

def _group_title(comparison):
    title = comparison.get('title')
    return title if title else None


def _latex_table(
    title,
    headers,
    rows,
    summary_columns,
    number_formatter=_latex_number,
    summary_number_formatter=None,
):
    if summary_number_formatter is None:
        summary_number_formatter = number_formatter
    header = 'Instance & ' + ' & '.join(headers) + r' \\'
    lines = [
        r'\begin{longtable}{l' + 'r' * len(headers) + '}',
        r'\caption{' + title + r'}\\',
        r'\hline',
        header,
        r'\hline',
        r'\endfirsthead',
        r'\hline',
        header,
        r'\hline',
        r'\endhead',
        r'\hline',
        r'\endfoot',
        r'\hline',
        r'\endlastfoot',
    ]
    for instance_id, values in rows:
        lines.append(_latex_escape(instance_id) + ' & ' + ' & '.join(number_formatter(value) for value in values) + r' \\')
    lines.append(r'\hline')
    for label, values in summary_columns:
        lines.append(_latex_escape(label) + ' & ' + ' & '.join(summary_number_formatter(value) for value in values) + r' \\')
    lines.append(r'\end{longtable}')
    return lines


def _latex_integer(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return '--'


def save_comparison_tables_latex(comparison, output_path):
    """Save runtime and score-deviation longtables for saved comparison results."""
    runtime_methods = ('exact', 'gat_exact', 'grasp', 'grasp_fast')
    score_methods = ('gat_exact', 'grasp', 'grasp_fast')
    instances = comparison.get('instances', [])
    runtime_rows = []
    deviation_rows = []
    runtime_values = {method: [] for method in runtime_methods}
    deviation_values = {method: [] for method in score_methods}

    for instance in instances:
        methods = instance.get('methods', {})
        runtime_row = []
        deviation_row = []
        exact_score = methods.get('exact', {}).get('objective_score')
        exact_score_valid = (
            isinstance(exact_score, (int, float))
            and not isinstance(exact_score, bool)
            and math.isfinite(exact_score)
        )

        for method in runtime_methods:
            result = methods.get(method, {})
            timed_out = bool(
                result.get('timed_out', False)
                or result.get('status') in {'time_limit', 'time_limit_exceeded', 'timeout'}
            )
            runtime = None if timed_out else (
                gat_exact_end_to_end_runtime(result)
                if method == 'gat_exact'
                else result.get('runtime')
            )
            valid_runtime = (
                isinstance(runtime, (int, float))
                and not isinstance(runtime, bool)
                and math.isfinite(runtime)
                and runtime >= 0
            )
            runtime_row.append(runtime if valid_runtime else None)
            if valid_runtime:
                runtime_values[method].append(runtime)

        for method in score_methods:
            score = methods.get(method, {}).get('objective_score')
            valid_score = (
                isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(score)
            )
            deviation = None
            if exact_score_valid and valid_score:
                if exact_score != 0:
                    deviation = 100.0 * (exact_score - score) / abs(exact_score)
                elif score == 0:
                    deviation = 0.0
            deviation_row.append(deviation)
            if deviation is not None:
                deviation_values[method].append(deviation)

        instance_id = instance.get('instance_label', instance.get('instance_id', ''))
        runtime_rows.append((instance_id, runtime_row))
        deviation_rows.append((instance_id, deviation_row))

    statistic_functions = (
        ('Minimum', min),
        ('Lower quartile', lambda values: _linear_quantile(values, 0.25)),
        ('Median', median),
        ('Upper quartile', lambda values: _linear_quantile(values, 0.75)),
        ('Maximum', max),
        ('Mean', mean),
    )

    def summary_rows(values_by_method):
        summaries = []
        for label, calculate in statistic_functions:
            values = [
                calculate(values_by_method[method]) if values_by_method[method] else None
                for method in values_by_method
            ]
            summaries.append((label, values))
        return summaries

    lines = [
        r'% Requires \usepackage{longtable}',
        r'% Gap = 100 * (Exact score - method score) / abs(Exact score).',
        r'% A zero Exact score yields 0 only when the method score is also zero.',
    ]
    lines.extend(_latex_table(
        'Runtime per test instance (seconds)',
        [_latex_escape(_plot_method_label(method)) for method in runtime_methods],
        runtime_rows,
        summary_rows(runtime_values),
    ))
    lines.append(r'\medskip')
    lines.extend(_latex_table(
        'Gap from Exact per test instance (percent)',
        [_latex_escape(_plot_method_label(method)) for method in score_methods],
        deviation_rows,
        summary_rows(deviation_values),
    ))
    lines.append('')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
    return output_path


def _solution_boxplot(comparison, output_path, metric):
    """Render one metric and persist the exact plotted observations."""
    import math
    import matplotlib.pyplot as plt
    method_values = {}
    unproven = 0
    valid = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    all_instances = comparison.get('instances', [])
    required_methods = sorted({
        method
        for instance in all_instances
        for method in instance.get('methods', {})
    })
    complete_instances = []
    for instance in all_instances:
        methods = instance.get('methods', {})
        timed_out = any(
            result.get('timed_out', False)
            or result.get('status') in {'time_limit', 'time_limit_exceeded', 'timeout'}
            for result in methods.values()
        )
        if set(required_methods).issubset(methods) and not timed_out:
            complete_instances.append(instance)
    for instance in complete_instances:
        methods = instance.get('methods', {})
        reference = methods.get('exact', {}).get('objective_score')
        if valid(reference) and not methods.get('exact', {}).get('reference_proven_optimal', False):
            unproven += 1
        for method, result in methods.items():
            values = method_values.setdefault(method, {'deviations': [], 'runtimes': [], 'undefined': 0})
            runtime = (
                gat_exact_end_to_end_runtime(result)
                if method == 'gat_exact'
                else result.get('runtime')
            )
            if valid(runtime):
                values['runtimes'].append(runtime)
            score = result.get('objective_score')
            deviation = None
            if valid(reference) and valid(score):
                if reference != 0:
                    deviation = 100.0 * (reference - score) / abs(reference)
                elif score == 0:
                    deviation = 0.0
            if deviation is None:
                values['undefined'] += 1
            else:
                values['deviations'].append(deviation)
    if not method_values:
        raise ValueError('No saved method observations to plot.')
    figure, axes = plt.subplots()
    # Hide Exact only in the score visualization; retain all reference computations.
    methods = sorted(m for m in method_values if metric != 'score' or m != 'exact')
    key = 'deviations' if metric == 'score' else 'runtimes'
    available = [(i, method_values[m][key]) for i, m in enumerate(methods, 1) if method_values[m][key]]
    if available:
        axes.boxplot([v for _, v in available], positions=[i for i, _ in available])
    else:
        axes.text(.5, .5, 'No defined observations', ha='center', va='center', transform=axes.transAxes)
    axes.set_xticks(range(1, len(methods) + 1))
    axes.set_xticklabels([_plot_method_label(method) for method in methods])
    axes.set_xlabel('Solver')
    if metric == 'score':
        axes.axhline(0, linestyle='--', alpha=.5)
        axes.set_ylabel('Gap (%)')
        axes.set_title(_group_title(comparison) or 'Gap by solver')
        figure.tight_layout()
    else:
        axes.set_ylabel('Runtime (seconds)')
        axes.set_yscale('log')
        axes.set_title(_group_title(comparison) or 'Runtime distribution by solver')
        figure.tight_layout()
    path = _save(figure, output_path)
    atomic_json(str(path) + '.comparison.json', {'metric': metric,
        'displayed_methods': methods,
        'hidden_methods': sorted(set(method_values) - set(methods)),
        'score_metric': '100 * (exact_score - method_score) / abs(exact_score)',
        'positive_means': 'lower_score_than_exact',
        'zero_reference_policy': 'zero_if_both_zero; otherwise_undefined',
        'reference': 'saved Exact result; not assumed proven optimal',
        'instances_with_reference_not_confirmed_optimal': unproven, 'methods': method_values})
    return path


def plot_solution_score_boxplot(comparison, output_path):
    return _solution_boxplot(comparison, output_path, 'score')


def plot_solution_runtime_boxplot(comparison, output_path):
    return _solution_boxplot(comparison, output_path, 'runtime')

def _save(figure, path, data=None):
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    if data is not None:
        atomic_json(str(path) + '.curve.json', data)
    return path

def _curve(row, peak_options=None, thresholds=None, max_removed=None):
    return pruning_curve(row['node_importance'], row['source'], row['sink'], peak_options, thresholds,
                         max_removed=max_removed)

def plot_importance_score_distribution(instances, output_path, bins=20):
    import math
    import matplotlib.pyplot as plt
    scores = [value for row in instances for value in row['node_importance'].values()]
    figure, axes = plt.subplots()
    counts, edges, _ = axes.hist(scores, bins=bins, range=(0, 1), weights=[100.0 / len(scores)] * len(scores))
    axes.set(
        xlim=(0, 1),
        xlabel='Predicted node importance',
        ylabel='Nodes (%)',
        title='Node importance distribution',
    )
    return _save(
        figure,
        output_path,
        {
            'bins': bins,
            'bin_edges': edges.tolist(),
            'node_percentages': counts.tolist(),
            'node_count': len(scores),
            'range': [0, 1],
        },
    )

# cumulative_pruned_count_top_v1
# pruning_count_chord_line_v1
# colored_node_count_points_v1
def plot_node_importance_by_threshold(instance, thresholds, output_path, peak_options=None, pruning_threshold=None, *, show_peaks=True, show_pruning_threshold=True, show_max_pruning_limit=True, show_nodes_per_tmax=False):
    """Cumulative pruned-node counts above the signed chord-distance panel."""
    import math
    from bisect import bisect_left, bisect_right
    from matplotlib.ticker import MaxNLocator
    import matplotlib.pyplot as plt
    # Same restricted peak search as evaluation: only peaks within the upper bound count.
    _limit = instance.get('pruning_upper_bound') or {}
    curve = _curve(instance, peak_options,
                   max_removed=_limit['maximum_removed_nodes'] if _limit.get('enabled') else None)
    scores = {int(node): value for node, value in instance['node_importance'].items()}
    endpoints = {int(instance['source']), int(instance['sink'])}
    items = sorted(scores.items(), key=lambda item: (item[1], item[0]))
    optimal_nodes = {int(node) for node in instance.get('exact_route', [])} if instance.get('exact_route_is_optimal', False) else set()
    removable = {node: value for node, value in scores.items() if node not in endpoints}
    actual = pruning_threshold if pruning_threshold is not None else instance.get('pruning_threshold')
    count_thresholds = sorted({
        0.0,
        1.0,
        *curve['thresholds'],
        *removable.values(),
        *(math.nextafter(value, 1.0) for value in removable.values()),
        *([actual] if actual is not None else []),
    })
    ordered_scores = sorted(removable.values())
    ordered_optimal_scores = sorted((value for node, value in removable.items() if node in optimal_nodes))
    pruned_counts = [bisect_left(ordered_scores, threshold) for threshold in count_thresholds]
    optimal_pruned_counts = [bisect_left(ordered_optimal_scores, threshold) for threshold in count_thresholds]
    figure, (axes, distance_axes) = plt.subplots(2, 1, sharex=True, figsize=(8, 8))
    # Each node is drawn at the count reached once it is itself pruned (threshold just
    # above its score), matching pruning_curve: the k-th least important node is at k.
    _node_points = [{
        'node_id': node,
        'threshold': score,
        'nodes_pruned': bisect_right(ordered_scores, score),
        'in_optimal_solution': node in optimal_nodes,
    } for node, score in sorted(removable.items(), key=lambda item: (item[1], item[0]))]
    _blue_points = [point for point in _node_points if not point['in_optimal_solution']]
    _orange_points = [point for point in _node_points if point['in_optimal_solution']]
    if _blue_points:
        axes.scatter(
            [p['threshold'] for p in _blue_points],
            [p['nodes_pruned'] for p in _blue_points],
            color='tab:blue',
            label='Other nodes',
            zorder=4,
        )
    if _orange_points:
        axes.scatter(
            [p['threshold'] for p in _orange_points],
            [p['nodes_pruned'] for p in _orange_points],
            color='tab:orange',
            label='Optimal nodes',
            zorder=5,
        )
    if instance.get('exact_route_is_optimal', False):
        pass
    else:
        axes.text(0.02, 0.95, 'Proven-optimal route unavailable', transform=axes.transAxes, va='top')
    _endpoint_points = []
    for _role, _node, _marker, _offset in [
        ('Source', int(instance['source']), '^', (7, 12)),
        ('Sink', int(instance['sink']), 's', (7, -18)),
    ]:
        _score = scores[_node]
        # Source/sink are never pruned; show the count once the threshold passes them.
        _count = bisect_right(ordered_scores, _score)
        _color = 'tab:orange' if _node in optimal_nodes else 'tab:blue'
        axes.scatter(
            [_score],
            [_count],
            color=_color,
            marker=_marker,
            s=95,
            edgecolors='black',
            linewidths=0.8,
            zorder=7,
            label=f'{_role}',
        )
        _endpoint_points.append({
            'role': _role.lower(),
            'node_id': _node,
            'threshold': _score,
            'nodes_pruned': _count,
            'always_retained': True,
            'in_optimal_solution': _node in optimal_nodes,
        })
    axes.set(ylabel='Nodes pruned', title=instance.get('title', str(instance['instance_id'])))
    axes.yaxis.set_major_locator(MaxNLocator(integer=True))
    limit = instance.get('pruning_upper_bound')
    if show_pruning_threshold and show_max_pruning_limit and limit and limit['enabled']:
        axes.axhline(
            limit['maximum_removed_nodes'],
            color='tab:purple',
            linestyle='--',
            label='Maximum nodes pruned',
        )
    if show_pruning_threshold and instance.get('actual_pruned_percentage') is not None:
        axes.axhline(len(instance.get('actual_removed_nodes',[])), linestyle=':', label='Actually removed nodes')
    maximum_pruning_threshold = None
    limit = instance.get('pruning_upper_bound') or {}
    if show_nodes_per_tmax and not (limit.get('enabled') and limit.get('mode') == 'nodes_per_tmax'):
        raise ValueError('Nodes-per-Tmax plot requires an enabled nodes_per_tmax pruning upper bound.')
    if show_nodes_per_tmax:
        maximum_removed = int(limit['maximum_removed_nodes'])
        ordered_removable_scores = sorted(removable.values())
        if ordered_removable_scores:
            maximum_pruning_threshold = (
                math.nextafter(ordered_removable_scores[maximum_removed - 1], math.inf)
                if maximum_removed > 0
                else ordered_removable_scores[0]
            )
            for target in (axes, distance_axes):
                target.axvline(
                    maximum_pruning_threshold,
                    color='tab:purple',
                    linestyle='-.',
                    label='Maximum pruning threshold' if target is axes else '_nolegend_',
                )
        else:
            maximum_pruning_threshold = 0.0
            for target in (axes, distance_axes):
                target.axvline(
                    maximum_pruning_threshold,
                    color='tab:purple',
                    linestyle='-.',
                    label='Maximum pruning threshold' if target is axes else '_nolegend_',
                )

    axes.set_ylim(-3, max(1, len(removable)) + 3)
    axes.grid(True, axis='y', alpha=0.2)
    _chord_thresholds = [curve['thresholds'][0], curve['thresholds'][-1]]
    _chord_counts = [bisect_left(ordered_scores, threshold) for threshold in _chord_thresholds]
    axes.plot(
        _chord_thresholds,
        _chord_counts,
        color='black',
        linestyle='--',
        linewidth=1.5,
        label='Chord',
        zorder=3,
    )
    distance_axes.plot(
        curve['thresholds'],
        curve['distances'],
        label='_nolegend_',
    )
    actual = pruning_threshold if pruning_threshold is not None else instance.get('pruning_threshold')
    if show_pruning_threshold and actual is not None:
        for target in (axes, distance_axes):
            target.axvline(actual, linestyle='--', label=f'Proposed threshold: {actual:.5g}')
    elif show_peaks and curve['elbow_index'] is not None:
        distance_axes.axvline(
            curve['selected_threshold'],
            linestyle=':',
            label='Diagnostic elbow, not saved pruning decision',
        )
    if axes.get_legend_handles_labels()[0]:
        axes.legend(loc='best')
    distance_axes.axhline(0.0, linestyle=':', linewidth=0.8)
    distance_axes.set(xlabel='Importance threshold', ylabel='Chord distance')
    if show_peaks:
        for _peak in curve.get('peaks', []):
            distance_axes.scatter([_peak['threshold']], [_peak['height']], color='0.5', marker='o', s=22, zorder=4)
        _selected_index = curve.get('elbow_index')
        if _selected_index is not None:
            distance_axes.scatter(
                [curve['thresholds'][_selected_index]],
                [curve['distances'][_selected_index]],
                color='tab:green',
                marker='*',
                s=110,
                zorder=7,
                label='Selected peak',
            )
        else:
            distance_axes.text(
                0.02,
                0.95,
                'No peak within upper bound: no pruning' if curve.get('search_limit_binding')
                else 'No significant peak: no pruning',
                transform=distance_axes.transAxes,
                va='top',
            )
    if distance_axes.get_legend_handles_labels()[0]:
        distance_axes.legend(loc='best')
    return _save(
        figure,
        output_path,
        {
            **(curve),
            'actual_pruning_threshold': actual,
            'pruning_upper_bound':instance.get('pruning_upper_bound'),
            'actual_removed_nodes':instance.get('actual_removed_nodes'),
            'show_peaks': show_peaks,
            'show_pruning_threshold': show_pruning_threshold,
            'maximum_nodes_per_tmax_pruning_threshold': maximum_pruning_threshold,
            'optimal_route_available': bool(instance.get('exact_route_is_optimal', False)),
            'highlighted_optimal_nodes': sorted((node for node, _ in items if node in optimal_nodes)),
            'count_thresholds': count_thresholds,
            'pruned_node_counts': pruned_counts,
            'optimal_pruned_node_counts': optimal_pruned_counts if instance.get('exact_route_is_optimal', False) else None,
            'removable_node_count': len(removable),
            'count_rule': 'score < threshold; source/sink excluded',
            'node_point_rule': 'nodes_pruned once the threshold passes the node (its own removal included)',
            'actual_pruned_node_count': len(instance['actual_removed_nodes']) if instance.get('actual_removed_nodes') is not None else None,
            'actual_optimal_pruned_node_count': len(set(instance.get('actual_removed_nodes',[])) & optimal_nodes) if instance.get('exact_route_is_optimal',False) else None,
            'chord_endpoints': {
                                   'thresholds': _chord_thresholds,
                                   'pruned_node_counts': _chord_counts,
                               },
            'node_points': _node_points,
            'endpoint_points': _endpoint_points,
        },
    )

def plot_node_importance_nodes_per_tmax(instance, thresholds, output_path, peak_options=None, pruning_threshold=None):
    """Plot threshold diagnostics with the nodes-per-Tmax pruning cap."""
    return plot_node_importance_by_threshold(
        instance,
        thresholds,
        output_path,
        peak_options,
        pruning_threshold,
        show_nodes_per_tmax=True,
    )


def plot_average_node_importance_by_threshold(instances, thresholds, output_path, peak_options=None):
    import matplotlib.pyplot as plt
    if not instances:
        raise ValueError('At least one instance is required.')
    curves = [_curve(row, peak_options, thresholds) for row in instances]
    values = [mean((curve['pruned_percentages'][index] for curve in curves)) for index in range(len(thresholds))]
    diagnostic = chord_analysis(thresholds, values, peak_options)
    figure, (axes, distance_axes) = plt.subplots(2, 1, sharex=True)
    axes.plot(thresholds, values, label='Threshold proposal curve')
    limits = [row['pruning_upper_bound'] for row in instances if (row.get('pruning_upper_bound') or {}).get('enabled')]
    actual = [row['actual_pruned_percentage'] for row in instances if row.get('actual_pruned_percentage') is not None]
    if len(limits) == len(instances):
        axes.axhline(mean(limit['maximum_removed_percentage'] for limit in limits),
                     linestyle='--', label='Mean pruning upper bound')
    if actual:
        axes.axhline(mean(actual), linestyle=':', label='Mean actual pruning')
    axes.legend()
    distance_axes.plot(thresholds, diagnostic['distances'])
    axes.set(ylabel='Mean nodes pruned (%)', title='Aggregate diagnostic, not a per-instance pruning decision')
    distance_axes.axhline(0.0, linestyle=':', linewidth=0.8)
    distance_axes.set(xlabel='Importance threshold', ylabel='Signed chord distance')
    return _save(figure, output_path, {'thresholds': thresholds, 'pruned_percentages': values, **diagnostic,
        'peak_search_note': 'full curve: the per-instance upper-bound search limit is not applied to aggregates'})

def plot_exact_route_retention_by_threshold(instances, thresholds, output_path, peak_options=None, title=None):
    import matplotlib.pyplot as plt
    if not instances:
        raise ValueError('At least one instance is required.')
    exact, other, total = ([], [], [])
    for threshold in thresholds:
        exact_values, other_values, total_values = ([], [], [])
        for row in instances:
            scores = {int(node): value for node, value in row['gat_exact']['node_importance'].items()}
            route = {int(node) for node in row['exact']['route']}
            removed = {node for node, value in scores.items() if node not in {row['source'], row['sink']} and value < threshold}
            exact_values.append(100.0 * len(removed & route) / len(scores))
            other_values.append(100.0 * len(removed - route) / len(scores))
            total_values.append(100.0 * len(removed) / len(scores))
        exact.append(mean(exact_values))
        other.append(mean(other_values))
        total.append(mean(total_values))
    figure, axes = plt.subplots()
    axes.plot(thresholds, exact, label='Optimal nodes')
    axes.plot(thresholds, other, label='Other nodes')
    axes.plot(thresholds, total, label='Total nodes')
    axes.set(
        xlabel='Importance threshold',
        ylabel='Mean nodes pruned (%)',
        title=title or 'Route retention',
    )
    axes.legend()
    return _save(
        figure,
        output_path,
        {
            'thresholds': thresholds,
            'reference_route_pruned': exact,
            'other_pruned': other,
            'total_pruned': total,
        },
    )

def _pruning_scatter_observations(instances):
    observations = []
    for instance in instances:
        removed = {int(node) for node in instance['removed_nodes']}
        exact_route = {int(node) for node in instance['exact_route']}
        observations.append({
            'instance_id': instance['instance_id'],
            'instance_label': instance.get('instance_label', instance['instance_id']),
            'optimal_pruned_nodes': len(removed & exact_route),
            'non_optimal_pruned_nodes': len(removed - exact_route),
        })
    return observations


def save_pruning_scatter_table_latex(instances, output_path, title=None):
    """Write per-instance pruning counts as a longtable."""
    observations = _pruning_scatter_observations(instances)
    if not observations:
        raise ValueError('At least one completed instance is required.')
    caption = 'Pruned nodes per test instance'
    if title:
        caption += ' (' + _latex_escape(title) + ')'
    headers = [
        'Non-opt',
        'Opt',
        'Total',
    ]
    rows = [(
        row['instance_label'],
        [
            row['non_optimal_pruned_nodes'],
            row['optimal_pruned_nodes'],
            row['non_optimal_pruned_nodes'] + row['optimal_pruned_nodes'],
        ],
    ) for row in observations]
    metric_values = [
        [row['non_optimal_pruned_nodes'] for row in observations],
        [row['optimal_pruned_nodes'] for row in observations],
        [row['non_optimal_pruned_nodes'] + row['optimal_pruned_nodes'] for row in observations],
    ]
    statistics = (
        ('Minimum', min),
        ('Lower quartile', lambda values: _linear_quantile(values, 0.25)),
        ('Median', median),
        ('Upper quartile', lambda values: _linear_quantile(values, 0.75)),
        ('Maximum', max),
        ('Mean', mean),
    )
    summary_columns = [
        (label, [calculate(values) for values in metric_values])
        for label, calculate in statistics
    ]
    lines = [r'% Requires \usepackage{longtable}']
    lines.extend(_latex_table(
        caption,
        [_latex_escape(header) for header in headers],
        rows,
        summary_columns,
        number_formatter=_latex_integer,
        summary_number_formatter=_latex_number,
    ))
    lines.append('')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
    return output_path


def plot_pruning_scatter(instances, output_path, title=None):
    """Plot optimal-route nodes pruned against other pruned nodes."""
    from collections import defaultdict
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    if not instances:
        raise ValueError('At least one completed instance is required.')
    observations = _pruning_scatter_observations(instances)
    grouped = defaultdict(list)
    for row in observations:
        coordinate = (row['optimal_pruned_nodes'], row['non_optimal_pruned_nodes'])
        grouped[coordinate].append(row['instance_id'])
    dots = [{
        'optimal_pruned_nodes': optimal_pruned,
        'non_optimal_pruned_nodes': non_optimal_pruned,
        'observation_count': len(instance_ids),
        'instance_ids': instance_ids,
    } for (optimal_pruned, non_optimal_pruned), instance_ids in grouped.items()]
    figure, axes = plt.subplots()
    axes.scatter(
        [dot['optimal_pruned_nodes'] for dot in dots],
        [dot['non_optimal_pruned_nodes'] for dot in dots],
        s=[max(180, 90 + 45 * len(str(dot['observation_count'])) ** 2) for dot in dots],
    )
    for dot in dots:
        axes.annotate(
            str(dot['observation_count']),
            (dot['optimal_pruned_nodes'], dot['non_optimal_pruned_nodes']),
            color='white',
            ha='center',
            va='center',
            fontsize=plt.rcParams['font.size'] - 2,
            fontweight='bold',
            zorder=3,
        )
    axes.set(
        xlabel='Optimal nodes pruned',
        ylabel='Non-optimal nodes pruned',
        title=title or 'Pruned nodes by optimality',
    )
    optimal_counts = [row['optimal_pruned_nodes'] for row in observations]
    non_optimal_counts = [row['non_optimal_pruned_nodes'] for row in observations]
    axes.set_xlim(min(optimal_counts) - 0.27, max(optimal_counts) + 0.27)
    axes.set_ylim(min(non_optimal_counts) - 0.27, max(non_optimal_counts) + 0.27)
    axes.xaxis.set_major_locator(MultipleLocator(1))
    axes.yaxis.set_major_locator(MultipleLocator(1))
    return _save(figure, output_path, {
        'x_metric': 'optimal_pruned_nodes',
        'y_metric': 'non_optimal_pruned_nodes',
        'optimal_nodes_definition': 'nodes on the proven-optimal Exact route',
        'dots': dots,
        'observations': observations,
    })

def plot_gap_runtime_scatter(comparison, output_path):
    """Plot one paired observation per instance/method against saved Exact.

    Positive gap means lower reward; positive runtime improvement means faster.
    No inference, solving, averaging, clipping, or jitter is performed.
    """
    import math
    import matplotlib.pyplot as plt

    def finite(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))

    observations, omitted = [], []
    for instance in comparison.get('instances', []):
        methods = instance.get('methods', {})
        exact = methods.get('exact', {})
        reference_score = exact.get('objective_score')
        reference_runtime = exact.get('runtime')
        for method in sorted(m for m in methods if m == 'grasp' or m.startswith('grasp_') or m == 'gat_exact'):
            result = methods.get(method)
            if result is None:
                continue
            reason = None
            score = result.get('objective_score')
            runtime = (
                gat_exact_end_to_end_runtime(result)
                if method == 'gat_exact'
                else result.get('runtime')
            )
            if not exact:
                reason = 'missing_exact_reference'
            elif not finite(reference_score) or not finite(score):
                reason = 'invalid_score'
            elif not finite(reference_runtime) or reference_runtime <= 0:
                reason = 'invalid_or_nonpositive_exact_runtime'
            elif not finite(runtime) or runtime < 0:
                reason = 'invalid_or_negative_method_runtime'
            elif reference_score == 0 and score != 0:
                reason = 'undefined_gap_zero_reference'
            if reason:
                omitted.append({'instance_id': instance['instance_id'],
                                'method': method, 'reason': reason})
                continue
            gap = (100.0 * (reference_score - score) / abs(reference_score)
                   if reference_score else 0.0)
            improvement = 100.0 * (reference_runtime - runtime) / reference_runtime
            if not finite(gap) or not finite(improvement):
                omitted.append({'instance_id': instance['instance_id'],
                                'method': method, 'reason': 'nonfinite_metric'})
                continue
            observations.append({
                'instance_id': instance['instance_id'], 'method': method,
                'gap_percent': gap, 'runtime_improvement_percent': improvement,
                'exact_score': reference_score, 'method_score': score,
                'exact_runtime_seconds': reference_runtime,
                'method_runtime_seconds': runtime,
                'reference_proven_optimal': bool(exact.get('reference_proven_optimal',
                                                          exact.get('optimal', False))),
                'exact_status': exact.get('status'), 'method_status': result.get('status'),
            })
    figure, axes = plt.subplots()
    # Display only pexact; preserve all computed observations in the sidecar.
    for method in ('gat_exact',):
        points = [row for row in observations if row['method'] == method]
        if points:
            axes.scatter([row['runtime_improvement_percent'] for row in points],
                         [row['gap_percent'] for row in points],
                         )
    axes.axvline(0, color='black', linestyle=':', linewidth=0.8)
    axes.set_xlabel('Runtime improvement (%)')
    axes.set_ylabel('Gap (%)')
    axes.set_title(_group_title(comparison) or 'Runtime improvement vs gap')
    if not observations:
        axes.text(.5, .5, 'No defined paired observations',
                  ha='center', va='center', transform=axes.transAxes)
    path = _save(figure, output_path)
    atomic_json(str(path) + '.comparison.json', {
        'displayed_methods': ['pexact'],
        'gap_metric': '100 * (exact_score - method_score) / abs(exact_score)',
        'runtime_metric': '100 * (exact_runtime - method_runtime) / exact_runtime',
        'positive_gap_means': 'lower_score_than_exact',
        'positive_runtime_improvement_means': 'faster_than_exact',
        'zero_reference_policy': 'zero_if_both_zero; otherwise_undefined',
        'reference': 'saved Exact result; not assumed proven optimal',
        'runtime_basis': 'saved end-to-end runtime; pexact includes inference, pruning and Exact',
        'pairing': 'per instance and method; does not require other methods',
        'observations': observations, 'omitted': omitted,
    })
    return path

