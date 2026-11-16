"""Experiment orchestration, solve-stage input loading and solver-result persistence."""
from __future__ import annotations
from orienteering.core.paths import same_path
import json
from time import perf_counter
from copy import deepcopy
from pathlib import Path
from orienteering.core.config import configured_path
from orienteering.core.artifacts import (
    SCHEMA_VERSION,
    atomic_json,
    manifest_signature,
    solve_parameters,
    validate_manifest,
    validate_solutions,
)
from orienteering.instances.data import load_input
from orienteering.core.config import _grasp_settings, _configured_solvers
from orienteering.solvers.exact import solve_instance_exact
from orienteering.solvers.grasp import solve_instance_grasp
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import validate_route, InfeasibleInstanceError
from orienteering.core.config import (
    DEFAULT_SETTINGS_PATH,
    STAGE_ORDER,
    DEFAULT_ALL_STAGES,
    load_settings,
)
from orienteering.instances.data import _load_scenario_manifest, _load_scenarios
from orienteering.core.artifacts import solution_file, _runtime_retry_required, _solver_attempt_parameters

def _solve_scenarios(scenarios, records, split_name, settings, results_directory, *, progress_offset=0, progress_total=None):
    directory = Path(results_directory) / split_name
    directory.mkdir(parents=True, exist_ok=True)
    paths = {r['instance_id']: r['path'] for r in records}
    selected = _configured_solvers(settings, split_name)
    g = _grasp_settings(settings, split_name)
    limit = settings.get('solver_time_limit_seconds')
    policy = settings.get('timeout_policy', 'exclude')
    rows = []
    total = progress_total if progress_total is not None else len(scenarios)
    split_start = perf_counter()
    for index, (iid, instance) in enumerate(scenarios):
        position = progress_offset + index + 1
        prefix = f'[solve] [{position}/{total}] [{split_name} {index + 1}/{len(scenarios)}] {iid}'
        instance_start = perf_counter()
        print(
            f'{prefix} | starting instance | n={len(instance.vertices)}, budget={instance.budget:.6g}',
            flush=True,
        )
        record = {'instance_id': iid, 'path': paths[iid]}
        path = solution_file(results_directory, split_name, record, settings, instance=instance, for_write=True)
        cache_path = solution_file(results_directory, split_name, record, settings, instance=instance)
        parameters = solve_parameters(settings, split_name, index, instance)
        row = {
            'schema_version': SCHEMA_VERSION,
            'instance_id': iid,
            'instance_file': paths[iid],
            'solve_parameters': parameters,
            'solver_outcomes': {},
        }
        if cache_path.exists():
            try:
                saved = json.loads(cache_path.read_text(encoding='utf-8'))
                validate_solutions(
                    [saved],
                    [(iid, instance)],
                    records,
                    settings,
                    split_name,
                    allow_runtime_retry=True,
                )
                if same_path(saved['instance_file'], paths[iid]):
                    row = saved
            except (ValueError, KeyError, TypeError):
                pass
        for method in selected:
            outcome = row['solver_outcomes'].get(method, {})
            retry_for_runtime = _runtime_retry_required(row, method, parameters)
            if not retry_for_runtime and outcome and outcome.get('status') != 'failed' and (method in row or not outcome.get('has_incumbent') or (outcome.get('timed_out') and policy == 'exclude')):
                print(
                    f"{prefix} | {method.upper()} | cached: {outcome.get('status', 'recorded')} (reused, not solved again)",
                    flush=True,
                )
                continue
            if retry_for_runtime:
                old_limit = _solver_attempt_parameters(row, method).get('time_limit')
                print(
                    f'{prefix} | {method.upper()} | retrying previous timeout: runtime limit {old_limit!r} -> {limit!r}',
                    flush=True,
                )
            print(f'{prefix} | {method.upper()} | solving...', flush=True)
            method_start = perf_counter()
            row.pop(method, None)
            # Keep each solver's actual attempt settings, not a relabelled current limit.
            row.setdefault('solver_parameters', {})[method] = deepcopy(parameters)
            row.get('skipped_solvers', {}).pop(method, None)
            # Any new solver attempt invalidates previously derived evaluation results.
            row.pop('gat_exact', None)
            row.pop('evaluation_outcomes', None)
            row.pop('evaluation_provenance', None)
            try:
                if method == 'exact':
                    result = solve_instance_exact(
                        instance,
                        settings['exact_solver'].get('subtour_constraints', 'lazy_sec'),
                        limit,
                    )
                else:
                    result = solve_instance_grasp(
                        instance,
                        g['iterations'],
                        g['alpha'],
                        g['k'],
                        g['seed'] + index,
                        limit,
                    )
                validate_route(instance, result['route'], result['score'])
                row[method] = result
                row.get('skipped_solvers', {}).pop(method, None)
                row['solver_outcomes'][method] = {
                    'status': result.get('status', 'completed'),
                    'timed_out': False,
                    'has_incumbent': True,
                    'runtime': result['runtime'],
                }
            except SolverTimeLimitExceeded as exc:
                outcome = {
                    'status': 'time_limit',
                    'timed_out': True,
                    'has_incumbent': exc.incumbent is not None,
                    'runtime': exc.runtime_seconds,
                }
                if exc.incumbent is not None:
                    validate_route(instance, exc.incumbent['route'], exc.incumbent['score'])
                    outcome['incumbent'] = exc.incumbent
                    if policy == 'keep_incumbent':
                        row[method] = exc.incumbent
                row['solver_outcomes'][method] = outcome
                row.setdefault('skipped_solvers', {})[method] = {
                    'reason': 'time_limit_exceeded',
                    'runtime_seconds': exc.runtime_seconds,
                    'time_limit_seconds': limit,
                }
            except InfeasibleInstanceError as exc:
                row['solver_outcomes'][method] = {
                    'status': 'infeasible',
                    'timed_out': False,
                    'has_incumbent': False,
                    'message': str(exc),
                }
            except RuntimeError as exc:
                row['solver_outcomes'][method] = {
                    'status': 'failed',
                    'timed_out': False,
                    'has_incumbent': False,
                    'message': str(exc),
                }
            atomic_json(path, row)
            recorded = row['solver_outcomes'][method]
            details = ''
            if method in row:
                details = f" | score={row[method]['score']:.6g}"
            elif recorded.get('timed_out'):
                details = ' | feasible incumbent saved' if recorded.get('has_incumbent') else ' | no feasible incumbent'
            if recorded.get('message'):
                details += f" | {recorded['message']}"
            print(
                f"{prefix} | {method.upper()} | {recorded['status']} | elapsed={perf_counter() - method_start:.2f}s{details}",
                flush=True,
            )
        # Materialize reused legacy flat results into the grouped layout as well.
        atomic_json(path, row)
        rows.append(row)
        print(
            f'{prefix} | instance finished | progress={100.0 * position / total:.1f}% | instance elapsed={perf_counter() - instance_start:.2f}s',
            flush=True,
        )
    print(
        f'[solve] {split_name} split finished: {len(rows)}/{len(scenarios)} instances processed | elapsed={perf_counter() - split_start:.2f}s',
        flush=True,
    )
    return rows

def _load_solved_instances(results_directory, split_name, inventory=None):
    """Read nested or legacy flat results; never silently merge conflicting duplicates."""
    directory = Path(results_directory) / split_name
    selected = {}
    for path in sorted(directory.rglob('*.json')):
        if inventory is not None and path.stem not in inventory:
            continue
        row = json.loads(path.read_text(encoding='utf-8'))
        iid = row.get('instance_id')
        if iid != path.stem:
            raise ValueError(f'Result filename/instance ID mismatch: {path}')
        if iid in selected:
            old_path, old_row = selected[iid]
            one_flat = (old_path.parent == directory) != (path.parent == directory)
            same_source = same_path(old_row.get('instance_file', ''), row.get('instance_file', ''))
            if not one_flat or not same_source:
                raise ValueError(f'Conflicting duplicate result files for {iid}: {old_path}, {path}')
            if path.parent == directory:
                continue
        selected[iid] = (path, row)
    return [selected[iid][1] for iid in sorted(selected)]


def _run_solve_stage(settings, manifest, results_directory):
    print('[solve] Loading training and testing inputs...', flush=True)
    stage_start = perf_counter()
    sources = {split: load_input(settings, 'solve', split) for split in ('training', 'testing')}
    selected = {split: records for split, (records, _) in sources.items()}
    selected.update({'schema_version': SCHEMA_VERSION, 'input_schema': 3, 'kind': 'solved_inputs'})
    selected['provenance'] = manifest_signature(selected, settings)
    validate_manifest(selected, settings)
    total = sum(len(scenarios) for _, scenarios in sources.values())
    print(
        f"[solve] Ready: {len(selected['training'])} training + {len(selected['testing'])} testing = {total} instances",
        flush=True,
    )
    offset = 0
    for split, (records, scenarios) in sources.items():
        print(
            f"[solve] Starting {split} split: {len(scenarios)} instances | solvers={', '.join(_configured_solvers(settings, split))}",
            flush=True,
        )
        _solve_scenarios(
            scenarios,
            records,
            split,
            settings,
            results_directory,
            progress_offset=offset,
            progress_total=total,
        )
        offset += len(scenarios)
    manifest_path = configured_path(settings['paths']['scenario_manifest'])
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous_manifest.get('training') == selected['training'] and 'training_selection' in previous_manifest:
            selected['training_selection'] = previous_manifest['training_selection']
    atomic_json(manifest_path, selected)
    print(
        f'[solve] Finished: {total}/{total} instances processed | elapsed={perf_counter() - stage_start:.2f}s',
        flush=True,
    )
    return selected

def run_experiment(settings_path=DEFAULT_SETTINGS_PATH, stages=None, plot_input=None, plot_split=None, model_selection=None, grasp_variants=None):
    """Run selected stages; generation never selects existing inputs."""
    settings = load_settings(settings_path)
    if grasp_variants is not None:
        from orienteering.analysis.grasp_variants import variants_from_config
        variants_from_config(grasp_variants)
        settings['_public'].setdefault('evaluation', {})['grasp_variants'] = grasp_variants
    if model_selection is not None:
        from orienteering.model.checkpoints import canonical_selection
        settings['_public']['train']['checkpoint'] = canonical_selection(model_selection)
    if plot_input is not None:
        settings['plotting']['input'] = plot_input
        settings['_public'].setdefault('plotting', {})['input'] = plot_input
    if plot_split is not None:
        settings['plotting']['split'] = plot_split
        settings['_public'].setdefault('plotting', {})['split'] = plot_split
    requested = [s.replace('-', '_') for s in stages or settings['experiment']['stages']]
    if any(s in {'grasp_analysis', 'grasp_test', 'grasp_count'} for s in requested):
        if plot_input is not None:
            settings['grasp_analysis']['input'] = plot_input
            settings['_public'].setdefault('analysis', {})['input'] = plot_input
        if plot_split is not None:
            settings['grasp_analysis']['split'] = plot_split
            settings['_public'].setdefault('analysis', {})['split'] = plot_split
    if 'plot' in requested:
        from orienteering.core.config import PLOT_STAGES
        requested = [s for s in requested if s != 'plot'] + list(PLOT_STAGES)
    unknown = set(requested) - set(STAGE_ORDER) - {'all'}
    if unknown:
        raise ValueError(f'Unknown stages: {sorted(unknown)}. Dataset assembly is part of train.')
    selected = list(dict.fromkeys([*DEFAULT_ALL_STAGES, *(s for s in requested if s != 'all')])) if 'all' in requested else requested
    if 'evaluate' in selected and settings['_public'].get('evaluation', {}).get('grasp_variants') is not None:
        selected = list(dict.fromkeys([*selected, 'evaluate_grasp']))
    if 'evaluate_grasp' in selected:
        from orienteering.analysis.grasp_variants import variants_from_config
        variants_from_config(settings['_public'].get('evaluation', {}).get('grasp_variants') or {})
    paths = {k: configured_path(v) for k, v in settings['paths'].items()}
    metadata = None
    for stage in STAGE_ORDER:
        if stage not in selected:
            continue
        print(f'[{stage}] Starting stage...', flush=True)
        if stage == 'scenarios':
            from orienteering.instances.generation import _run_scenario_stage
            _run_scenario_stage(settings, paths['scenario_manifest'])
        elif stage == 'solve':
            _run_solve_stage(settings, {}, paths['results'])
        elif stage in {'grasp_analysis', 'grasp_test', 'grasp_count'}:
            from orienteering.analysis.grasp import _run_grasp_analysis_stage
            _run_grasp_analysis_stage(
                settings,
                {},
                paths['results'],
                paths['plots'],
                visited_points_only=stage == 'grasp_test',
                count_only=stage == 'grasp_count',
            )
        elif stage == 'evaluate_grasp':
            from orienteering.analysis.grasp_variants import run_grasp_variants
            run_grasp_variants(settings, paths['results'], paths['plots'])
        elif stage.startswith('plot_'):
            from orienteering.model.checkpoints import resolve_checkpoint
            paths['model'] = resolve_checkpoint(configured_path(settings['paths']['model']),
                settings['_public']['train'].get('checkpoint'))
            from orienteering.plotting.commands import run_plot
            run_plot(settings, stage, paths['model'], paths['results'], paths['plots'])
        else:
            manifest = _load_scenario_manifest(paths['scenario_manifest'])
            if manifest.get('kind') == 'empty':
                raise ValueError('No solved input inventory. Run solve first.')
            validate_manifest(manifest, settings)
            if stage == 'train':
                from orienteering.model.training import _run_training_stage
                metadata = _run_training_stage(settings, paths['dataset'], paths['model'], paths['metadata'])
            elif stage == 'evaluate':
                from orienteering.model.checkpoints import resolve_checkpoint
                paths['model'] = resolve_checkpoint(configured_path(settings['paths']['model']),
                    settings['_public']['train'].get('checkpoint'))
                from orienteering.pipeline.evaluation import _persist_evaluation
                inventory = {r['instance_id'] for r in manifest['testing']}
                _persist_evaluation(
                    _load_scenarios(manifest['testing']),
                    _load_solved_instances(paths['results'], 'testing', inventory),
                    settings,
                    paths['model'],
                    paths['results'],
                )
        print(f'[{stage}] Stage complete.', flush=True)
    return {
        'stages': selected,
        'output_directory': str(configured_path(settings['_public']['output_directory'])),
        'metadata': metadata,
    }
