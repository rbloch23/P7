"""Opt-in testing-set GRASP parameter grid, independent of training labels."""
from __future__ import annotations
from itertools import product
from pathlib import Path
from statistics import mean
import json
import math
from orienteering.core.artifacts import atomic_json, fingerprint, file_fingerprint
from orienteering.core.config import _grasp_settings
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import load_input, validate_route, InfeasibleInstanceError
from orienteering.solvers.grasp import solve_instance_grasp


def variants_from_config(config):
    """Evaluate the Cartesian product, removing duplicate parameter pairs."""
    alphas, iterations = config.get('alphas'), config.get('iterations')
    if not isinstance(alphas, list) or not alphas or not isinstance(iterations, list) or not iterations:
        raise ValueError('grasp_variants requires nonempty alphas and iterations lists.')
    if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a)
           or not 0 <= a <= 1 for a in alphas):
        raise ValueError('GRASP alpha values must be finite numbers between 0 and 1.')
    if any(isinstance(i, bool) or not isinstance(i, int) or i <= 0 for i in iterations):
        raise ValueError('GRASP iterations must be positive integers.')
    return [{'id': f'grasp_alpha_{a!r}_iterations_{i}', 'alpha': a, 'iterations': i}
            for a, i in product(sorted(set(float(a) for a in alphas)), sorted(set(iterations)))]


def _metrics(result, exact):
    """Signed reward loss and wall-clock saving against saved Exact incumbent."""
    metrics = {'gap_percent': None, 'runtime_improvement_percent': None,
               'reference_proven_optimal': bool(exact and exact.get('optimal', False))}
    if not result or not exact:
        return metrics
    score, reference = result.get('score'), exact.get('score')
    runtime, reference_runtime = result.get('runtime'), exact.get('runtime')
    finite = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if finite(score) and finite(reference):
        if reference:
            metrics['gap_percent'] = 100 * (reference - score) / abs(reference)
        elif score == 0:
            metrics['gap_percent'] = 0.0
    if finite(runtime) and runtime >= 0 and finite(reference_runtime) and reference_runtime > 0:
        metrics['runtime_improvement_percent'] = 100 * (reference_runtime - runtime) / reference_runtime
    return metrics


def _run_one(instance, parameters, limit, policy):
    try:
        result = solve_instance_grasp(instance, time_limit_seconds=limit, **parameters)
        validate_route(instance, result['route'], result['score'])
        return result, {'status': 'completed', 'timed_out': False, 'runtime': result['runtime']}
    except SolverTimeLimitExceeded as exc:
        result = exc.incumbent if policy == 'keep_incumbent' else None
        if result is not None:
            result = dict(result, runtime=exc.runtime_seconds, status='time_limit', timed_out=True)
            validate_route(instance, result['route'], result['score'])
        return result, {'status': 'time_limit', 'timed_out': True, 'runtime': exc.runtime_seconds,
                        'has_incumbent': exc.incumbent is not None}
    except InfeasibleInstanceError as exc:
        return None, {'status': 'infeasible', 'timed_out': False, 'message': str(exc)}


def _summarize(rows, variants):
    summary = {}
    paired_ids = [row['instance_id'] for row in rows
                  if all(row['variants'][v['id']]['result'] is not None for v in variants)]
    for variant in variants:
        entries = [row['variants'][variant['id']] for row in rows]
        successful = [entry for entry in entries if entry['result'] is not None]
        item = {**variant, 'attempted_count': len(entries), 'available_count': len(successful),
                'completed_count': sum(e['outcome']['status'] == 'completed' for e in entries),
                'timeout_count': sum(e['outcome']['timed_out'] for e in entries),
                'infeasible_count': sum(e['outcome']['status'] == 'infeasible' for e in entries)}
        for name, values in (
            ('score', [e['result']['score'] for e in successful]),
            ('runtime', [e['result']['runtime'] for e in successful]),
            ('gap_percent', [e['gap_percent'] for e in successful if e['gap_percent'] is not None]),
            ('runtime_improvement_percent', [e['runtime_improvement_percent'] for e in successful
                                           if e['runtime_improvement_percent'] is not None]),
        ):
            item[f'mean_{name}'] = mean(values) if values else None
            item[f'{name}_count'] = len(values)
        summary[variant['id']] = item
    return {'instance_count': len(rows), 'common_instance_ids': paired_ids,
            'common_instance_count': len(paired_ids), 'variants': summary,
            'aggregation': 'Available results per variant; counts may differ. Use common_instance_ids for paired analysis.'}


def _plot(rows, variants, directory):
    """No inference or solving. Each series contains individual instance dots."""
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    plotted = False
    for variant in variants:
        entries = [row['variants'][variant['id']] for row in rows]
        points = [e for e in entries if e['result'] is not None and e['gap_percent'] is not None
                  and e['runtime_improvement_percent'] is not None]
        if points:
            ax.scatter([e['runtime_improvement_percent'] for e in points],
                       [e['gap_percent'] for e in points],
                       label=f"alpha={variant['alpha']:g}, iterations={variant['iterations']} (n={len(points)})")
            plotted = True
    ax.set(xlabel='Runtime improvement vs Exact (%)', ylabel='Solution gap vs Exact (%)',
           title='GRASP variants: solution quality versus runtime improvement')
    if plotted:
        ax.legend()
    else:
        ax.text(.5, .5, 'No defined paired Exact observations', ha='center', va='center', transform=ax.transAxes)
    fig.tight_layout()
    path = directory / 'grasp_variants_gap_runtime_scatter.png'
    fig.savefig(path)
    plt.close(fig)
    atomic_json(str(path) + '.comparison.json', {'variants': variants, 'instances': rows})
    return str(path)


def run_grasp_variants(settings, results_directory, plots_directory):
    """Run every variant on the same selected testing inputs; never overwrite baseline results."""
    from orienteering.core.artifacts import solution_file, validate_solutions
    from orienteering.instances.data import instance_group_directory
    config = settings['_public'].get('evaluation', {}).get('grasp_variants')
    if config is None:
        raise ValueError('Configure evaluation.grasp_variants or pass both --grasp-alphas and --grasp-iterations.')
    variants = variants_from_config(config)
    base = _grasp_settings(settings, 'testing')
    limit = settings.get('solver_time_limit_seconds')
    policy = settings.get('timeout_policy', 'exclude')
    if policy not in {'exclude', 'keep_incumbent'}:
        raise ValueError('Unsupported timeout policy: ' + str(policy))
    records, scenarios = load_input(settings, 'solve', 'testing')
    record_by_id = {r['instance_id']: r for r in records}
    solve_indices = {r['instance_id']: index for index, r in enumerate(records)}
    # Exact is optional, but any saved reference must pass existing compatibility checks.
    saved = {}
    for iid, instance in scenarios:
        path = solution_file(results_directory, 'testing', record_by_id[iid], settings, instance=instance)
        if path.is_file():
            row = json.loads(path.read_text(encoding='utf-8'))
            validate_solutions([row], [(iid, instance)], [record_by_id[iid]], settings, 'testing', solve_indices=solve_indices)
            saved[iid] = row
    parameters = {'variants': variants, 'seed': base['seed'], 'k': base['k'],
                  'time_limit_seconds': limit, 'timeout_policy': policy,
                  'exact_references': {iid: row.get('exact') for iid, row in saved.items()},
                  'input_sha256': {r['instance_id']: file_fingerprint(r['path']) for r in records}}
    # Full fingerprint prevents close alpha values from colliding even if labels round alike.
    if len({v['id'] for v in variants}) != len(variants):
        for index, variant in enumerate(variants):
            variant['id'] = f"grasp_variant_{index}_alpha_{variant['alpha']!r}_iterations_{variant['iterations']}"
    run_id = fingerprint(parameters)
    output = Path(results_directory) / 'grasp_variants' / run_id
    rows, groups = [], {}
    for position, (iid, instance) in enumerate(scenarios, 1):
        exact = saved.get(iid, {}).get('exact')
        if exact and exact.get('timed_out') and policy == 'exclude':
            exact = None
        row = {'instance_id': iid, 'exact': exact, 'variants': {}}
        for variant in variants:
            print(f"[evaluate_grasp] [{position}/{len(scenarios)}] {iid} | {variant['id']}", flush=True)
            solver_parameters = {key: base[key] for key in ('seed', 'k')}
            solver_parameters.update(alpha=variant['alpha'], iterations=variant['iterations'])
            result, outcome = _run_one(instance, solver_parameters, limit, policy)
            row['variants'][variant['id']] = {'parameters': solver_parameters, 'result': result,
                                            'outcome': outcome, **_metrics(result, exact)}
        rows.append(row)
        group = instance_group_directory(Path('testing'), instance, settings['scenario']['map_size'])
        groups.setdefault(str(group), []).append(row)
        # Incremental persistence keeps completed instances if interrupted.
        atomic_json(output / 'comparison.json', {'parameters': parameters, 'instances': rows})
    summary = _summarize(rows, variants)
    atomic_json(output / 'comparison.json', {'parameters': parameters, 'instances': rows})
    atomic_json(output / 'summary.json', summary)
    plots = []
    for group, group_rows in groups.items():
        atomic_json(output / group / 'summary.json', _summarize(group_rows, variants))
        plots.append(_plot(group_rows, variants, Path(plots_directory) / 'grasp_variants' / run_id / group))
    return {'results_directory': str(output), 'plots': plots, 'summary': summary}
