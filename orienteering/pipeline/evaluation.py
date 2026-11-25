
# adjacent_peak_relative_v1
"""End-to-end GAT evaluation, reference semantics, coverage and paired comparisons."""
from __future__ import annotations
from statistics import mean, median
from time import perf_counter
from orienteering.solvers.exact import solve_instance_exact
from orienteering.model.pruning import predict_relevance, prune_vertices, pruning_curve, upper_bound_max_removed
from orienteering.core.runtime import SolverTimeLimitExceeded, gat_exact_end_to_end_runtime
from orienteering.instances.data import validate_route
from pathlib import Path
from orienteering.core.artifacts import SCHEMA_VERSION, atomic_json, file_fingerprint, provenance, require_complete
from orienteering.core.config import configured_path
from orienteering.model.pruning import load_gat_model
from orienteering.instances.data import InfeasibleInstanceError

def evaluate_gat_exact(instance, model, pruning_k_percentage, map_size, subtour_constraints='lazy_sec', pruning_method='percentage', importance_threshold=None, time_limit_seconds=None, *, progress_prefix=None, peak_options=None, upper_bound=None):
    start = perf_counter()
    if progress_prefix:
        print(f'{progress_prefix} | GAT_EXACT | predicting node importance...', flush=True)
    inference_start = perf_counter()
    probabilities = predict_relevance(instance, model, map_size)
    inference_runtime = perf_counter() - inference_start
    if progress_prefix:
        print(f'{progress_prefix} | GAT_EXACT | pruning nodes...', flush=True)
    pruning_start = perf_counter()
    from orienteering.model.pruning_limit import pruning_limit
    limit = pruning_limit(len(instance.vertices), instance.budget, map_size, upper_bound,
                          len({instance.source, instance.sink}))
    elbow = None
    if pruning_method == 'elbow':
        # Only peaks removing at most the upper bound are eligible; otherwise no pruning.
        elbow = pruning_curve(probabilities, instance.source, instance.sink, peak_options,
                              max_removed=upper_bound_max_removed(limit))
        threshold = elbow['selected_threshold']
    else:
        threshold = importance_threshold
    (reduced, removed) = prune_vertices(
        instance,
        probabilities,
        pruning_k_percentage,
        method='threshold' if pruning_method == 'elbow' else pruning_method,
        importance_threshold=threshold,
        peak_options=peak_options,
        upper_bound=upper_bound, map_size=map_size,
    )
    pruning_runtime = perf_counter() - pruning_start
    details = {
        'pruning_upper_bound': limit,
        'actual_pruned_percentage': 100 * len(removed) / len(instance.vertices),
        'pruning_threshold_is_proposal': True,
        'removed_nodes': sorted(removed),
        'pruned_node_count': len(removed),
        'node_importance': probabilities,
        'retained_node_count': len(reduced.vertices),
        'source': instance.source,
        'sink': instance.sink,
        'pruning_method': pruning_method,
        'inference_runtime': inference_runtime,
        'pruning_runtime': pruning_runtime,
        'runtime_includes_pruning': True,
    }
    if threshold is not None:
        details['selected_importance_threshold'] = threshold
    if elbow is not None:
        details['elbow_selection_reason'] = elbow['selection_reason']
        details['elbow_search_max_removed_nodes'] = elbow['max_removed_nodes']
        details['elbow_search_limit_threshold'] = elbow['search_limit_threshold']
    if progress_prefix:
        threshold_text = f' | threshold={threshold:.6g}' if threshold is not None else ''
        if elbow is not None and elbow['selection_reason'] != 'selected_peak':
            threshold_text += f" | {elbow['selection_reason']}"
        print(
            f'{progress_prefix} | GAT_EXACT | retained={len(reduced.vertices)}/{len(instance.vertices)}, removed={len(removed)}{threshold_text}',
            flush=True,
        )
    try:
        remaining = None if time_limit_seconds is None else time_limit_seconds - (perf_counter() - start)
        if remaining is not None and remaining <= 0:
            metrics = validate_route(reduced, [reduced.source, reduced.sink])
            raise SolverTimeLimitExceeded(
                perf_counter() - start,
                {
                    'route': [reduced.source, reduced.sink],
                    'score': metrics.score,
                    'objective': metrics.score,
                    'length': metrics.length,
                    'remaining_budget': metrics.remaining_budget,
                    'optimal': False,
                    'status': 'time_limit',
                    'timed_out': True,
                    'has_incumbent': True,
                    'trivial_fallback': True,
                },
            )
        if progress_prefix:
            print(f'{progress_prefix} | GAT_EXACT | solving pruned instance with EXACT...', flush=True)
        result = solve_instance_exact(reduced, subtour_constraints, remaining)
    except SolverTimeLimitExceeded as exc:
        incumbent = exc.incumbent
        if incumbent is None:
            # No solution on the pruned instance: fall back to source->sink (score 0).
            from orienteering.solvers.exact import trivial_incumbent
            incumbent = trivial_incumbent(reduced, perf_counter() - start)
        if incumbent is not None:
            _rename_pruned_bound(incumbent)
            incumbent.update(details)
            incumbent['runtime'] = perf_counter() - start
        raise SolverTimeLimitExceeded(perf_counter() - start, incumbent) from exc
    _rename_pruned_bound(result)
    result.update(details)
    result['runtime'] = perf_counter() - start
    return result


def _rename_pruned_bound(result):
    """A bound on the pruned instance is not a bound on the original instance."""
    if 'objective_bound' in result:
        result['pruned_objective_bound'] = result.pop('objective_bound')

def add_percentage_gaps(results):
    reference = 'exact' if 'exact' in results else 'grasp'
    if reference not in results:
        raise ValueError('A reference solver is required.')
    score = results[reference]['score']
    proven = reference == 'exact' and results[reference].get('optimal', False)
    for r in results.values():
        r.update({
            'gap_percent': 100.0 * (score - r['score']) / score if score else 0.0 if r['score'] == 0 else None,
            'gap_reference': reference,
            'gap_kind': 'optimality_gap' if proven else 'relative_score_difference',
            'reference_proven_optimal': proven,
            'zero_reference_policy': 'zero_if_both_zero; otherwise_undefined',
        })
    return results

def summarize_comparison(instances):
    summary = {}
    for method in sorted({m for row in instances for m in row['methods']}):
        rows = [r['methods'][method] for r in instances if method in r['methods']]
        gaps = [r['gap_percent'] for r in rows if r.get('gap_percent') is not None]
        runtimes = [
            runtime
            for r in rows
            if (runtime := (gat_exact_end_to_end_runtime(r) if method == 'gat_exact' else r['runtime'])) is not None
        ]
        item = {
            'instance_count': len(rows),
            'mean_objective_score': mean((r['objective_score'] for r in rows)),
            'mean_gap_percent': mean(gaps) if gaps else None,
            'median_gap_percent': median(gaps) if gaps else None,
            'gap_denominator': len(gaps),
            'undefined_gap_count': len(rows) - len(gaps),
            'mean_runtime_seconds': mean(runtimes),
            'median_runtime_seconds': median(runtimes),
            'mean_remaining_budget': mean((r['remaining_budget'] for r in rows)),
        }
        paired = []
        for row in instances:
            ref = 'exact' if 'exact' in row['methods'] else 'grasp'
            if method != ref and method in row['methods'] and (ref in row['methods']):
                paired.append((ref, row['methods'][ref], row['methods'][method]))
        if paired:
            labels = {p[0] for p in paired}
            label = next(iter(labels)) if len(labels) == 1 else 'reference'
            speedups = []
            for (_, reference_result, compared_result) in paired:
                reference_runtime = reference_result['runtime']
                compared_runtime = (
                    gat_exact_end_to_end_runtime(compared_result)
                    if method == 'gat_exact'
                    else compared_result['runtime']
                )
                if (
                    isinstance(reference_runtime, (int, float))
                    and isinstance(compared_runtime, (int, float))
                    and reference_runtime > 0
                    and compared_runtime > 0
                ):
                    speedups.append(reference_runtime / compared_runtime)
            if speedups:
                item[f'mean_speedup_vs_{label}'] = mean(speedups)
            item['speedup_denominator'] = len(speedups)
            item['paired_instance_count'] = len(paired)
            matches = sum((abs(r['objective_score'] - c['objective_score']) <= 1e-09 for (_, r, c) in paired))
            item[f'{label}_match_count'] = matches
            item[f'{label}_match_rate'] = matches / len(paired)
        summary[method] = item
    return {'instance_count': len(instances), 'methods': summary}

def _persist_evaluation(scenarios, solved_instances, settings, model_path, results_directory, *, records=None):
    stage_start = perf_counter()
    print('[evaluate] Validating testing inputs and saved solver results...', flush=True)
    output=settings['_public']['evaluation'].get('output_directory')
    directory = configured_path(output) if output else Path(results_directory)
    from orienteering.pipeline.selection import evaluation_methods, validate_saved
    methods = evaluation_methods(settings, solved_instances)
    policy = settings.get('timeout_policy', 'exclude')
    require_complete([iid for (iid, _) in scenarios], solved_instances, 'Testing results')
    if records is None:
        records = [{'instance_id': row['instance_id'], 'path': row['instance_file']} for row in solved_instances]
    validate_saved(solved_instances, scenarios, records)
    atomic_json(directory / 'evaluation_inventory.json', {'records': records, 'methods': methods})
    total = len(solved_instances)
    print(
        f"[evaluate] Ready: {total} testing instances | methods={', '.join(methods)} | timeout policy={policy}",
        flush=True,
    )
    if 'gat_exact' in methods and scenarios:
        print('[evaluate] Loading GAT model...', flush=True)
    model = load_gat_model(str(model_path), settings['gat']) if 'gat_exact' in methods and scenarios else None
    instances = dict(scenarios)
    paired = []
    available = []
    attempts = []
    skipped = []
    pruning_records = []
    coverage = {m: {
        'attempted_count': 0,
        'completed_count': 0,
        'timeout_count': 0,
        'feasible_count': 0,
        'failed_count': 0,
        'infeasible_count': 0,
    } for m in methods}
    for (position, solved) in enumerate(solved_instances, 1):
        iid = solved['instance_id']
        instance = instances[iid]
        prefix = f'[evaluate] [{position}/{total}] [testing] {iid}'
        instance_start = perf_counter()
        print(
            f'{prefix} | starting instance | n={len(instance.vertices)}, budget={instance.budget:.6g}',
            flush=True,
        )
        results = {}
        outcomes = {}
        for method in methods:
            method_start = perf_counter()
            if method != 'gat_exact':
                print(
                    f'{prefix} | {method.upper()} | reading saved solve-stage result (not solving again)...',
                    flush=True,
                )
                outcome = dict(solved.get('solver_outcomes', {}).get(method, {}))
                if not outcome:
                    raise ValueError(f'Missing outcome: {iid}/{method}. Rerun solve.')
                if method in solved and (policy == 'keep_incumbent' or not outcome.get('timed_out')):
                    results[method] = dict(solved[method])
            else:
                print(f'{prefix} | GAT_EXACT | evaluating...', flush=True)
                p = settings['pruning']
                try:
                    result = evaluate_gat_exact(
                        instance,
                        model,
                        p.get('k'),
                        model.map_size,
                        settings['exact_solver'].get('subtour_constraints', 'lazy_sec'),
                        pruning_method=p.get('method', 'percentage'),
                        importance_threshold=p.get('importance_threshold'),
                        time_limit_seconds=settings.get('solver_time_limit_seconds'),
                        progress_prefix=prefix,
                        upper_bound=p.get('upper_bound'),
                        peak_options={key: settings['pruning'][key] for key in ('peak_selection', 'min_peak_height_fraction', 'min_peak_prominence_fraction', 'min_left_peak_prominence_fraction', 'min_right_peak_prominence_fraction') if key in settings['pruning']},
                    )
                    results[method] = result
                    outcome = {
                        'status': result.get('status', 'completed'),
                        'timed_out': False,
                        'has_incumbent': True,
                        'runtime': result['runtime'],
                        'time_limit': settings.get('solver_time_limit_seconds'),
                    }
                except SolverTimeLimitExceeded as exc:
                    outcome = {
                        'status': 'time_limit',
                        'timed_out': True,
                        'has_incumbent': exc.incumbent is not None,
                        'runtime': exc.runtime_seconds,
                        'time_limit': settings.get('solver_time_limit_seconds'),
                    }
                    if exc.incumbent is not None:
                        outcome['incumbent'] = exc.incumbent
                        if exc.incumbent.get('trivial_fallback'):
                            outcome['trivial_fallback'] = True
                        if policy == 'keep_incumbent':
                            results[method] = exc.incumbent
                except InfeasibleInstanceError as exc:
                    outcome = {
                        'status': 'infeasible',
                        'has_incumbent': False,
                        'timed_out': False,
                        'message': str(exc),
                    }
                except RuntimeError as exc:
                    outcome = {
                        'status': 'failed',
                        'has_incumbent': False,
                        'timed_out': False,
                        'message': str(exc),
                    }
            details_text = ''
            if method in results:
                details_text = f" | score={results[method]['score']:.6g}"
            if outcome.get('timed_out'):
                incumbent_text = 'feasible incumbent saved' if outcome.get('has_incumbent') else 'no feasible incumbent'
                details_text += f' | {incumbent_text}'
            if outcome.get('message'):
                details_text += f" | {outcome['message']}"
            eligibility = 'included in available results' if method in results else 'excluded from available results'
            source_text = 'saved result reused' if method != 'gat_exact' else 'evaluation outcome'
            print(
                f"{prefix} | {method.upper()} | {outcome.get('status', 'recorded')} | {source_text} | elapsed={perf_counter() - method_start:.2f}s{details_text} | {eligibility}",
                flush=True,
            )
            outcomes[method] = outcome
            c = coverage[method]
            c['attempted_count'] += 1
            c['timeout_count'] += int(outcome.get('timed_out', False))
            c['feasible_count'] += int(outcome.get('has_incumbent', False))
            c['failed_count'] += int(outcome.get('status') == 'failed')
            c['infeasible_count'] += int(outcome.get('status') == 'infeasible')
            c['completed_count'] += int(outcome.get('has_incumbent', False) and (not outcome.get('timed_out', False)))
            if method in results:
                validate_route(instance, results[method]['route'], results[method]['score'])
        if 'exact' in results or 'grasp' in results:
            add_percentage_gaps(results)
        else:
            for r in results.values():
                r.update({'gap_percent': None, 'gap_kind': 'no_reference', 'reference_proven_optimal': False})
        row = {
            'instance_id': iid,
            'methods': {m: {
                'runtime': gat_exact_end_to_end_runtime(r) if m == 'gat_exact' else r['runtime'],
                'objective_score': r['score'],
                'remaining_budget': r['remaining_budget'],
                'gap_percent': r.get('gap_percent'),
                'gap_kind': r.get('gap_kind'),
                'reference_proven_optimal': r.get('reference_proven_optimal', False),
                'status': r.get('status', 'completed'),
                'runtime_includes_pruning': r.get('runtime_includes_pruning', m != 'gat_exact'),
                **({'inference_runtime': r['inference_runtime']} if r.get('inference_runtime') is not None else {}),
                **({'pruning_runtime': r['pruning_runtime']} if r.get('pruning_runtime') is not None else {}),
            } for m, r in results.items()},
        }
        available.append(row)
        if set(results) == set(methods):
            paired.append(row)
        else:
            skipped.append({
                'instance_id': iid,
                'reason': 'incomplete_paired_comparison',
                'unavailable_methods': sorted(set(methods) - set(results)),
                'timed_out_solvers': sorted((m for m, o in outcomes.items() if o.get('timed_out'))),
            })
        solved.update(results)
        if 'gat_exact' not in results:
            solved.pop('gat_exact', None)
        solved['evaluation_outcomes'] = outcomes
        solved['evaluation_methods'] = methods
        solved['evaluation_provenance'] = provenance(
            {
                'solve_parameters': solved['solve_parameters'],
                'model_sha256': file_fingerprint(model_path) if model is not None else None,
            },
            {
                'methods': methods,
                'pruning': {**settings['pruning'], '_chord_distance_version': 'signed_unweighted_v1', '_peak_search': 'within_upper_bound_v1'},
                'timeout_policy': policy,
                'time_limit': settings.get('solver_time_limit_seconds'),
            },
        )
        solved['evaluation_recipe']={'pruning':settings['pruning'],'map_size':model.map_size if model else settings['scenario']['map_size'],
            'model_sha256':file_fingerprint(model_path) if model else None,'methods':methods}
        from orienteering.pipeline.files import result_directory
        output=settings['_public']['evaluation'].get('output_directory')
        destination=configured_path(output) if output else result_directory(settings,'evaluation','testing')
        source_path=solved.get('_source_result_file')
        target=Path(source_path) if source_path and not output else destination/(iid+'.json')
        atomic_json(target,solved)
        attempts.append({'instance_id': iid, 'outcomes': outcomes})
        gat = results.get('gat_exact', outcomes.get('gat_exact', {}).get('incumbent'))
        if gat and 'node_importance' in gat:
            pruning_records.append({
                'instance_id': iid,
                'source': instance.source,
                'sink': instance.sink,
                'pruned_node_count': gat['pruned_node_count'],
                'pruned_nodes': gat['removed_nodes'],
                'selected_importance_threshold': gat.get('selected_importance_threshold'),
                'node_importance': gat['node_importance'],
            })
        pair_status = 'complete paired comparison' if set(results) == set(methods) else 'incomplete paired comparison'
        print(
            f'{prefix} | instance finished | progress={100.0 * position / total:.1f}% | instance elapsed={perf_counter() - instance_start:.2f}s | {pair_status}',
            flush=True,
        )
    print('[evaluate] Writing comparison summary and evaluation artifacts...', flush=True)
    for c in coverage.values():
        n = c['attempted_count']
        c['completion_rate'] = c['completed_count'] / n if n else None
        c['timeout_rate'] = c['timeout_count'] / n if n else None
    atomic_json(
        directory / 'comparison.json',
        {
            'schema_version': SCHEMA_VERSION,
            'timeout_policy': policy,
            'attempted_instance_count': len(scenarios),
            'coverage': coverage,
            'summary': summarize_comparison(paired),
            'instances': paired,
            'skipped_instances': skipped,
            'all_available_summary': summarize_comparison(available),
            'all_available_instances': available,
            'attempted_outcomes': attempts,
            'metric_policy': 'summary uses complete pairs; all_available_summary uses policy-eligible results per method; undefined gaps excluded with denominators',
        },
    )
    if 'gat_exact' in methods:
        atomic_json(
            directory / 'evaluation_manifest.json',
            {
                'schema_version': SCHEMA_VERSION,
                'method': 'gat_exact',
                'pruning': {**settings['pruning'], '_chord_distance_version': 'signed_unweighted_v1', '_peak_search': 'within_upper_bound_v1'},
                'instances': pruning_records,
            },
        )
    print(
        f'[evaluate] Finished: {total}/{total} instances processed | complete pairs={len(paired)} | incomplete pairs={len(skipped)} | elapsed={perf_counter() - stage_start:.2f}s',
        flush=True,
    )
    return paired

