"""Comparison plots and tables for instances where at least one solver timed out.

Completed instances keep the original renderers in charts.py (gap to the saved
Exact result). Timed-out instances are rendered here instead:

* every method's best result at the limit is used (saved incumbent);
* the score reference is Gurobi's ObjBound from the full-instance Exact run, or
  Exact's proven-optimal score when Exact itself finished;
* timed-out runtimes are censored at the time limit, so they are lower bounds.

Plotting never solves anything; it only reads saved solver/evaluation outcomes.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import mean, median

from orienteering.core.artifacts import atomic_json
from orienteering.core.runtime import gat_exact_end_to_end_runtime

TIMEOUT_STATUSES = {'time_limit', 'time_limit_exceeded', 'timeout'}
TABLE_METHODS = ('exact', 'gat_exact', 'grasp', 'grasp_fast')
GAP_METRIC = '100 * (objective_bound - method_score) / objective_bound'


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_method(name):
    return name in {'exact', 'grasp', 'gat_exact'} or name.startswith('grasp_')


def _result_timed_out(result):
    return bool(result) and bool(result.get('timed_out') or result.get('status') in TIMEOUT_STATUSES)


def _outcomes(row):
    """Evaluation outcomes (newer) take precedence over solve outcomes."""
    return {**row.get('solver_outcomes', {}), **row.get('evaluation_outcomes', {})}


def comparison_results(row):
    """Return {method: (result, timed_out, outcome)} including saved timeout incumbents."""
    outcomes = _outcomes(row)
    results = {}
    for method in sorted(m for m in set(row) | set(outcomes) if _is_method(m)):
        outcome = outcomes.get(method, {})
        saved = row.get(method) if isinstance(row.get(method), dict) else None
        result = saved or outcome.get('incumbent')
        if not result:
            continue  # Failed, infeasible, or a timeout without any incumbent.
        results[method] = (result, bool(outcome.get('timed_out') or _result_timed_out(result)), outcome)
    return results


def any_timed_out(row, results=None):
    """True when any solver (with or without an incumbent) hit its time limit."""
    results = comparison_results(row) if results is None else results
    return any(timed_out for _, timed_out, _ in results.values()) or any(
        outcome.get('timed_out') for method, outcome in _outcomes(row).items() if _is_method(method))


def method_runtime(method, result, outcome=None):
    runtime = gat_exact_end_to_end_runtime(result) if method == 'gat_exact' else result.get('runtime')
    if not _finite(runtime) and outcome:
        runtime = outcome.get('runtime')
    return runtime if _finite(runtime) and runtime >= 0 else None


def score_reference(row, results=None):
    """Return (bound, source) or (None, reason) for one timed-out instance."""
    results = comparison_results(row) if results is None else results
    outcome = _outcomes(row).get('exact', {})
    if 'exact' not in results and not outcome:
        return None, 'missing_exact_run'
    result, timed_out, outcome = results.get('exact', (row.get('exact') or {}, bool(outcome.get('timed_out')), outcome))
    if not timed_out and result.get('optimal'):
        return float(result['score']), 'exact_proven_optimal'
    for candidate in (outcome.get('objective_bound'), result.get('objective_bound')):
        if _finite(candidate):
            return float(candidate), 'gurobi_objbound'
    return None, 'objbound_unavailable'


def gap_to_bound(bound, score):
    if not _finite(bound) or not _finite(score):
        return None
    if bound != 0:
        return 100.0 * (bound - score) / abs(bound)
    return 0.0 if score == 0 else None


def _time_limit(row, method):
    """The limit this method actually ran with; None if it was not recorded.

    pexact is run by evaluate, so its limit lives in evaluation_outcomes. Solve-stage
    methods record their attempt in solver_parameters. The top-level solve_parameters
    is written once when the result file is created and is never used here, because it
    goes stale when a method is retried with a different limit.
    """
    candidates = (
        row.get('evaluation_outcomes', {}).get(method, {}).get('time_limit'),
        row.get('solver_parameters', {}).get(method, {}).get('time_limit'),
        row.get('solver_outcomes', {}).get(method, {}).get('time_limit'),
    )
    for value in candidates:
        if _finite(value):
            return float(value)
    return None


def build_timeout_comparison(title, entries):
    """entries: [(instance_id, row)]. Instances without a valid bound are dropped."""
    instances, dropped = [], []
    for iid, row in entries:
        results = comparison_results(row)
        bound, source = score_reference(row, results)
        if bound is None:
            dropped.append({'instance_id': iid, 'reason': source})
            continue
        methods = {}
        for method, (result, timed_out, outcome) in results.items():
            methods[method] = {
                'objective_score': result.get('score'),
                'runtime': method_runtime(method, result, outcome),
                'timed_out': timed_out,
                'time_limit': _time_limit(row, method),
                'trivial_fallback': bool(result.get('trivial_fallback') or outcome.get('trivial_fallback')),
                'status': result.get('status', outcome.get('status')),
                'gap_percent': gap_to_bound(bound, result.get('score')),
            }
        limits = sorted({m['time_limit'] for m in methods.values() if m['timed_out'] and m['time_limit'] is not None})
        instances.append({
            'instance_id': iid,
            'objective_bound': bound,
            'bound_source': source,
            'exact_timed_out': bool(methods.get('exact', {}).get('timed_out')),
            'time_limits': limits,
            'methods': methods,
        })
    return {'title': title, 'instances': instances, 'dropped_instances': dropped}


def _save(figure, path):
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _label(method):
    from orienteering.plotting.charts import _plot_method_label
    return _plot_method_label(method)


def _common_sidecar(comparison):
    return {
        'subset': 'timed_out: at least one solver reached its time limit',
        'instance_ids': [row['instance_id'] for row in comparison['instances']],
        'dropped_instances': comparison.get('dropped_instances', []),
        'bound_sources': {row['instance_id']: row['bound_source'] for row in comparison['instances']},
    }


def _timeout_boxplot(comparison, output_path, metric):
    import matplotlib.pyplot as plt
    rows = comparison['instances']
    methods = sorted({m for row in rows for m in row['methods']})
    key = 'gap_percent' if metric == 'score' else 'runtime'
    values = {m: [] for m in methods}
    censored = {m: [] for m in methods}
    trivial = {m: 0 for m in methods}
    for row in rows:
        for method, result in row['methods'].items():
            value = result[key]
            if value is None:
                continue
            values[method].append(value)
            if result['timed_out']:
                censored[method].append(value)
            trivial[method] += int(result['trivial_fallback'])
    figure, axes = plt.subplots()
    available = [(i, values[m]) for i, m in enumerate(methods, 1) if values[m]]
    if available:
        axes.boxplot([v for _, v in available], positions=[i for i, _ in available])
    else:
        axes.text(.5, .5, 'No defined observations', ha='center', va='center', transform=axes.transAxes)
    axes.set_xticks(range(1, len(methods) + 1))
    axes.set_xticklabels([_label(m) for m in methods])
    axes.set_xlabel('Solver')
    limits = sorted({limit for row in rows for limit in row['time_limits']})
    if metric == 'score':
        axes.axhline(0, linestyle='--', alpha=.5)
        axes.set_ylabel('Gap to Gurobi bound (%)')
        axes.set_title(comparison.get('title') or 'Gap to Gurobi bound by solver')
    else:
        points = [(i, v) for i, m in enumerate(methods, 1) for v in censored[m]]
        if points:
            axes.scatter([i for i, _ in points], [v for _, v in points], marker='x', color='tab:red',
                         zorder=4, label='Timed out (true runtime ≥ value)')
        for limit in limits:
            axes.axhline(limit, color='tab:red', linestyle='--', linewidth=1, label=f'Time limit ({limit:g} s)')
        axes.set_ylabel('Runtime (seconds)')
        axes.set_yscale('log')
        axes.set_title(comparison.get('title') or 'Runtime distribution by solver')
        if axes.get_legend_handles_labels()[0]:
            axes.legend(loc='best')
    path = _save(figure, output_path)
    atomic_json(str(path) + '.comparison.json', {
        **_common_sidecar(comparison),
        'metric': metric,
        'displayed_methods': methods,
        'score_metric': GAP_METRIC,
        'reference': 'Gurobi ObjBound of the full-instance Exact run; Exact proven-optimal score when Exact finished',
        'positive_means': 'lower_score_than_bound; an upper limit on the true optimality gap',
        'runtime_censoring': 'timed-out runtimes are recorded at the limit and are lower bounds on the true runtime',
        'time_limits_seconds': limits,
        'methods': {m: {'values': values[m], 'timed_out_values': censored[m],
                        'trivial_fallback_count': trivial[m]} for m in methods},
    })
    return path


def plot_timeout_score_boxplot(comparison, output_path):
    return _timeout_boxplot(comparison, output_path, 'score')


def plot_timeout_runtime_boxplot(comparison, output_path):
    return _timeout_boxplot(comparison, output_path, 'runtime')


def plot_timeout_gap_runtime_scatter(comparison, output_path):
    """pexact gap to the bound against runtime improvement over (possibly censored) Exact."""
    import matplotlib.pyplot as plt
    observations, omitted = [], []
    for row in comparison['instances']:
        exact = row['methods'].get('exact')
        pexact = row['methods'].get('gat_exact')
        reason = None
        if pexact is None:
            reason = 'missing_pexact_result'
        elif exact is None or not _finite(exact['runtime']) or exact['runtime'] <= 0:
            reason = 'invalid_or_missing_exact_runtime'
        elif pexact['runtime'] is None:
            reason = 'invalid_pexact_runtime'
        elif pexact['gap_percent'] is None:
            reason = 'undefined_gap'
        if reason:
            omitted.append({'instance_id': row['instance_id'], 'reason': reason})
            continue
        observations.append({
            'instance_id': row['instance_id'],
            'gap_percent': pexact['gap_percent'],
            'runtime_improvement_percent': 100.0 * (exact['runtime'] - pexact['runtime']) / exact['runtime'],
            'objective_bound': row['objective_bound'],
            'bound_source': row['bound_source'],
            'pexact_score': pexact['objective_score'],
            'exact_runtime_seconds': exact['runtime'],
            'pexact_runtime_seconds': pexact['runtime'],
            'exact_timed_out': exact['timed_out'],
            'pexact_timed_out': pexact['timed_out'],
            'improvement_is_lower_bound': exact['timed_out'],
        })
    figure, axes = plt.subplots()
    groups = (
        (True, 'o', 'Exact timed out (improvement is a lower bound)'),
        (False, 's', 'Exact completed'),
    )
    for exact_timed_out, marker, label in groups:
        points = [o for o in observations if o['exact_timed_out'] == exact_timed_out]
        if points:
            axes.scatter([o['runtime_improvement_percent'] for o in points],
                         [o['gap_percent'] for o in points], marker=marker, label=label)
    axes.axvline(0, color='black', linestyle=':', linewidth=0.8)
    axes.set_xlabel('Runtime improvement (%)')
    axes.set_ylabel('Gap to Gurobi bound (%)')
    axes.set_title(comparison.get('title') or 'Runtime improvement vs gap')
    if observations:
        axes.legend(loc='best')
    else:
        axes.text(.5, .5, 'No defined paired observations', ha='center', va='center', transform=axes.transAxes)
    path = _save(figure, output_path)
    atomic_json(str(path) + '.comparison.json', {
        **_common_sidecar(comparison),
        'displayed_methods': ['pexact'],
        'gap_metric': GAP_METRIC,
        'runtime_metric': '100 * (exact_runtime - pexact_runtime) / exact_runtime',
        'interpretation': ('When Exact timed out its runtime is the limit, so the improvement is a lower bound; '
                           'the gap is measured against a bound, so it overstates the true optimality gap.'),
        'observations': observations,
        'omitted': omitted,
    })
    return path


def _cell(value, dagger):
    if not _finite(value):
        return '--'
    return f'{value:.3f}' + (r'$^\dagger$' if dagger else '')


def _table(title, headers, rows, summaries, footnote):
    from orienteering.plotting.charts import _latex_escape
    header = 'Instance & ' + ' & '.join(headers) + r' \\'
    width = len(headers) + 1
    lines = [
        r'\begin{longtable}{l' + 'r' * len(headers) + '}',
        r'\caption{' + title + r'}\\',
        r'\hline', header, r'\hline', r'\endfirsthead',
        r'\hline', header, r'\hline', r'\endhead',
        r'\hline', r'\endfoot',
        r'\hline',
        r'\multicolumn{' + str(width) + r'}{l}{\footnotesize ' + footnote + r'}\\',
        r'\endlastfoot',
    ]
    for instance_id, cells in rows:
        lines.append(_latex_escape(instance_id) + ' & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\hline')
    for label, values in summaries:
        lines.append(_latex_escape(label) + ' & ' + ' & '.join(_cell(v, False) for v in values) + r' \\')
    lines.append(r'\end{longtable}')
    return lines


def save_timeout_comparison_tables_latex(comparison, output_path):
    """Runtime (at timeout) and gap-to-ObjBound longtables for timed-out instances."""
    from orienteering.plotting.charts import _latex_escape, _linear_quantile
    statistics = (
        ('Minimum', min),
        ('Lower quartile', lambda v: _linear_quantile(v, 0.25)),
        ('Median', median),
        ('Upper quartile', lambda v: _linear_quantile(v, 0.75)),
        ('Maximum', max),
        ('Mean', mean),
    )
    tables = {}
    for key in ('runtime', 'gap_percent'):
        rows, collected = [], {m: [] for m in TABLE_METHODS}
        for instance in comparison['instances']:
            cells = []
            for method in TABLE_METHODS:
                result = instance['methods'].get(method, {})
                value = result.get(key)
                cells.append(_cell(value, result.get('timed_out', False)))
                if _finite(value):
                    collected[method].append(value)
            rows.append((instance.get('instance_label', instance['instance_id']), cells))
        summaries = [(label, [fn(collected[m]) if collected[m] else None for m in TABLE_METHODS])
                     for label, fn in statistics]
        tables[key] = (rows, summaries)
    headers = [_latex_escape(_label(m)) for m in TABLE_METHODS]
    limits = sorted({limit for row in comparison['instances'] for limit in row['time_limits']})
    limit_text = ' (' + ', '.join(f'{v:g}' for v in limits) + ' s)' if limits else ''
    lines = [
        r'% Requires \usepackage{longtable}',
        r'% Instances where at least one solver reached its time limit.',
        r'% Gap = 100 * (bound - method score) / bound, where bound is Gurobi ObjBound',
        "% from the full-instance Exact run, or Exact's proven-optimal score if Exact finished.",
    ]
    dropped = comparison.get('dropped_instances', [])
    if dropped:
        lines.append('% Omitted (no valid bound): ' + ', '.join(d['instance_id'] for d in dropped))
    lines.extend(_table(
        'Runtime per timed-out test instance (seconds)', headers, *tables['runtime'],
        r'$^\dagger$Reached the time limit' + limit_text + '; the true runtime is at least this value.'))
    lines.append(r'\medskip')
    lines.extend(_table(
        'Gap to Gurobi bound per timed-out test instance (percent)', headers, *tables['gap_percent'],
        r'$^\dagger$Best solution found before the time limit.'))
    lines.append('')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
    return output_path
