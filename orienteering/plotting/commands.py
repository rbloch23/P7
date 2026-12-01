"""Three grouped plotting stages; never solves or runs model inference."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json
from orienteering.core.paths import scenario_group
from orienteering.core.config import PLOT_STAGES
PLOT_TYPES = (
    'plot_instance',
    'plot_exact',
    'plot_grasp',
    'plot_gat_exact',
    'plot_score_boxplot',
    'plot_runtime_boxplot',
    'plot_gap_runtime_scatter',
    'plot_importance_distribution',
    'plot_node_importance',
    'plot_node_importance_no_peaks',
    'plot_node_importance_nodes_per_tmax',
    'plot_average_importance',
    'plot_route_retention',
    'plot_pruning_scatter',
)
from orienteering.core.artifacts import atomic_json
from orienteering.instances.data import load_input


def _instance_plot_title(instance_id, instance):
    suffix = instance_id.rsplit('_', 1)[-1]
    index = suffix if suffix.isdigit() else instance_id
    return f'N={len(instance.vertices)}, tmax={format(instance.budget, ".12g")}, ID={index}'


def _diagnostic(iid, instance, row):
    exact = row.get('exact', {})
    proven = bool(exact.get('optimal', False))
    gat = row['gat_exact']
    return {'instance_id': iid, 'title': _instance_plot_title(iid, instance),
            'source': instance.source, 'sink': instance.sink,
            'node_importance': gat['node_importance'],
            'pruning_threshold': gat.get('selected_importance_threshold'),
            'pruning_upper_bound': gat.get('pruning_upper_bound'),
            'exact_route': exact.get('route', []) if proven else [],
            'exact_route_is_optimal': proven}


def _load_selected(settings, split, stage, results_directory, model_path, selected_ids=None):
    input_stage = 'plot'
    records, scenarios = load_input(settings, input_stage, split)
    if selected_ids is not None:
        records = [v for v in records if v['instance_id'] in selected_ids]
        scenarios = [(iid, inst) for iid, inst in scenarios if iid in selected_ids]
    if stage == 'plot_instance':
        return [(iid, instance, {}) for iid, instance in scenarios]
    ids = {iid for iid, _ in scenarios}
    # Use the already filtered selection, including renderer-specific eligible IDs.
    from orienteering.pipeline.files import find_result,result_directory,validate_row
    rows=[]
    for iid,instance in scenarios:
        path=find_result(result_directory(settings,'plotting',split),iid)
        if path is None:raise ValueError('Missing saved plot result: '+iid)
        row=json.loads(path.read_text());validate_row(row,instance);rows.append(row)
    by_id={row['instance_id']:row for row in rows}
    method = stage.removeprefix('plot_') if stage.startswith('plot_grasp_') else {'plot_exact': 'exact', 'plot_grasp': 'grasp', 'plot_gat_exact': 'gat_exact'}.get(stage)
    needs_gat = stage in {'plot_gat_exact', 'plot_importance_distribution',
                         'plot_node_importance', 'plot_node_importance_no_peaks', 'plot_average_importance', 'plot_route_retention'}
    for row in rows:
        iid = row['instance_id']
        if method and method not in row:
            raise ValueError(f'{iid}: no saved {method} solution. Run solve/evaluate or change the selection.')
        if needs_gat and 'gat_exact' not in row:
            raise ValueError(f'{iid}: no saved GAT importance scores. Run evaluate first.')
        if stage == 'plot_route_retention' and 'exact' not in row:
            raise ValueError(f'{iid}: route retention requires a saved Exact route.')
    return [(iid, instance, by_id[iid]) for iid, instance in scenarios]


def _render_plot_type(settings, stage, model_path, results_directory, plots_directory, selected_ids=None):
    """Preflight the full selection, then write only the requested plot type."""
    from orienteering.plotting import charts
    from orienteering.plotting.routes import plot_instance
    if stage not in PLOT_TYPES and not stage.startswith('plot_grasp_'):
        raise ValueError('Unknown internal plot renderer.')
    split = settings['plotting'].get('split', 'testing')
    splits = ('training', 'testing') if split == 'both' else (split,)
    selected = {s: _load_selected(settings, s, stage, results_directory, model_path, selected_ids) for s in splits}
    thresholds = [i / 100 for i in range(101)]  # Diagnostic grid, not histogram bins.
    recipes=[row['evaluation_recipe'] for entries in selected.values() for _,_,row in entries if row.get('evaluation_recipe')]
    if recipes and any(recipe!=recipes[0] for recipe in recipes):raise ValueError('Selected plots mix evaluation recipes; choose one results folder.')
    pruning = recipes[0]['pruning'] if recipes else settings['pruning']
    peak_options = {key: pruning[key] for key in (
        'peak_selection', 'min_peak_height_fraction', 'min_peak_prominence_fraction',
        'min_left_peak_prominence_fraction', 'min_right_peak_prominence_fraction') if key in pruning}
    paths = []
    def group_title(group_entries):
        instance = group_entries[0][1]
        return f'N={len(instance.vertices)}, tmax={format(instance.budget, ".12g")}'
    for split, entries in selected.items():
        groups = defaultdict(list)
        for iid, instance, row in entries:
            groups[scenario_group(instance, settings['scenario']['map_size'])].append((iid, instance, row))
        for group, group_entries in sorted(groups.items()):
            destination = Path(plots_directory) / split / group
            if stage in {'plot_instance', 'plot_exact', 'plot_grasp', 'plot_gat_exact', 'plot_node_importance', 'plot_node_importance_no_peaks', 'plot_node_importance_nodes_per_tmax'} or stage.startswith('plot_grasp_'):
                for iid, instance, row in group_entries:
                    method_name = stage.removeprefix('plot_')
                    name = 'pexact' if method_name == 'gat_exact' else method_name
                    path = destination / iid / (name + '.png')
                    if stage in {'plot_node_importance', 'plot_node_importance_no_peaks', 'plot_node_importance_nodes_per_tmax'}:
                        diagnostic = _diagnostic(iid, instance, row)
                        paths.append(charts.plot_node_importance_by_threshold(
                            diagnostic,
                            thresholds,
                            path,
                            peak_options,
                            diagnostic['pruning_threshold'],
                            show_peaks=stage != 'plot_node_importance_no_peaks',
                            show_pruning_threshold=stage != 'plot_node_importance_no_peaks',
                            show_max_pruning_limit=stage != 'plot_node_importance',
                            show_nodes_per_tmax=stage == 'plot_node_importance_nodes_per_tmax',
                        ))
                    else:
                        method = stage.removeprefix('plot_')
                        result = row.get(method, {})
                        paths.append(plot_instance(instance, path, route=result.get('route'),
                            title=_instance_plot_title(iid, instance), faded_nodes=set(result.get('removed_nodes', [])),
                            runtime_seconds=result.get('runtime', float('nan')) if method != 'instance' else None,
                            show_node_labels=False))
            elif stage in COMPARISON_STAGES:
                paths.extend(_render_comparison_subsets(
                    settings, stage, split, destination, group_entries, group_title(group_entries)))
            else:
                path = destination / (stage.removeprefix('plot_') + '.png')
                if stage in COMPARISON_STAGES:
                    comparison = {'title': group_title(group_entries),
                        'instances': [{'instance_id': iid,
                        'methods': {method: {
                            **(row[method]),
                            'objective_score': row[method]['score'],
                            'reference_proven_optimal': bool(row[method].get('optimal', False)),
                        } for method in row if method in {'exact', 'grasp', 'gat_exact'} or method.startswith('grasp_')}}
                        for iid, _, row in group_entries]}
                    renderer = {
                        'plot_score_boxplot': charts.plot_solution_score_boxplot,
                        'plot_runtime_boxplot': charts.plot_solution_runtime_boxplot,
                        'plot_gap_runtime_scatter': charts.plot_gap_runtime_scatter,
                    }[stage]
                    paths.append(renderer(comparison, path))
                    if stage == 'plot_runtime_boxplot':
                        paths.append(charts.save_comparison_tables_latex(
                            comparison,
                            destination / 'comparison_tables.tex',
                        ))
                elif stage == 'plot_route_retention':
                    retention = [{'instance_id': iid, 'source': instance.source, 'sink': instance.sink,
                        'exact': row['exact'], 'gat_exact': row['gat_exact']} for iid, instance, row in group_entries]
                    paths.append(charts.plot_exact_route_retention_by_threshold(
                        retention,
                        thresholds,
                        path,
                        peak_options,
                        title=group_title(group_entries),
                    ))
                elif stage == 'plot_pruning_scatter':
                    observations = [{
                        'instance_id': iid,
                        'instance_label': _instance_plot_title(iid, instance),
                        'removed_nodes': row['gat_exact']['removed_nodes'],
                        'exact_route': row['exact']['route'],
                    } for iid, instance, row in group_entries]
                    paths.append(charts.plot_pruning_scatter(
                        observations,
                        path,
                        title=group_title(group_entries),
                    ))
                    paths.append(charts.save_pruning_scatter_table_latex(
                        observations,
                        destination / 'pruning_scatter_table.tex',
                        title=group_title(group_entries),
                    ))
                else:
                    diagnostics = [_diagnostic(iid, instance, row) for iid, instance, row in group_entries]
                    if stage == 'plot_importance_distribution':
                        paths.append(charts.plot_importance_score_distribution(
                            diagnostics,
                            path,
                            settings['plotting'].get('bins', 20),
                        ))
                    elif stage == 'plot_average_importance':
                        paths.append(charts.plot_average_node_importance_by_threshold(
                            diagnostics,
                            thresholds,
                            path,
                            peak_options,
                        ))
                atomic_json(str(path) + '.selection.json', {'stage': stage, 'split': split,
                    'input': settings['plotting'].get('input', {'mode': 'grid'}),
                    'instance_ids': [iid for iid, _, _ in group_entries]})
    for path in paths:
        print(f'[{stage}] Saved {path}', flush=True)
    return paths


COMPARISON_STAGES = {'plot_score_boxplot', 'plot_runtime_boxplot', 'plot_gap_runtime_scatter'}


def _render_comparison_subsets(settings, stage, split, destination, group_entries, title):
    """Write completed/ (unchanged renderers) and timed_out/ (incumbents vs ObjBound)."""
    from orienteering.plotting import charts, timeouts
    completed, timed_out = [], []
    for iid, instance, row in group_entries:
        results = timeouts.comparison_results(row)
        (timed_out if timeouts.any_timed_out(row, results) else completed).append(
            (iid, instance, row, results))
    name = stage.removeprefix('plot_') + '.png'
    paths = []

    def selection(path, ids, subset, **extra):
        atomic_json(str(path) + '.selection.json', {'stage': stage, 'split': split, 'subset': subset,
            'input': settings['plotting'].get('input', {'mode': 'grid'}), 'instance_ids': ids, **extra})

    if completed:
        comparison = {'title': title, 'instances': [{'instance_id': iid,
            'instance_label': _instance_plot_title(iid, instance), 'methods': {method: {
            **result,
            'objective_score': result['score'],
            'reference_proven_optimal': bool(result.get('optimal', False)),
        } for method, (result, _, _) in results.items()}}
            for iid, instance, _, results in completed]}
        renderer = {
            'plot_score_boxplot': charts.plot_solution_score_boxplot,
            'plot_runtime_boxplot': charts.plot_solution_runtime_boxplot,
            'plot_gap_runtime_scatter': charts.plot_gap_runtime_scatter,
        }[stage]
        path = renderer(comparison, destination / 'completed' / name)
        paths.append(path)
        if stage == 'plot_runtime_boxplot':
            paths.append(charts.save_comparison_tables_latex(
                comparison, destination / 'completed' / 'comparison_tables.tex'))
        selection(path, [iid for iid, _, _, _ in completed], 'completed')
    else:
        print(f'[{stage}] {split}/{title}: no completed instances; skipping completed/{name}.', flush=True)

    if timed_out:
        comparison = timeouts.build_timeout_comparison(
            title, [(iid, row) for iid, _, row, _ in timed_out])
        instance_labels = {iid: _instance_plot_title(iid, instance)
                           for iid, instance, _, _ in timed_out}
        for instance in comparison['instances']:
            instance['instance_label'] = instance_labels[instance['instance_id']]
        dropped = comparison['dropped_instances']
        if dropped:
            print(f'[{stage}] {split}/{title}: {len(dropped)} timed-out instance(s) have no Gurobi bound and are '
                  'omitted (rerun solve with existing_results="retry_timeouts", then evaluate): '
                  + ', '.join(f"{d['instance_id']} ({d['reason']})" for d in dropped), flush=True)
        if comparison['instances']:
            renderer = {
                'plot_score_boxplot': timeouts.plot_timeout_score_boxplot,
                'plot_runtime_boxplot': timeouts.plot_timeout_runtime_boxplot,
                'plot_gap_runtime_scatter': timeouts.plot_timeout_gap_runtime_scatter,
            }[stage]
            path = renderer(comparison, destination / 'timed_out' / name)
            paths.append(path)
            if stage == 'plot_runtime_boxplot':
                paths.append(timeouts.save_timeout_comparison_tables_latex(
                    comparison, destination / 'timed_out' / 'comparison_tables.tex'))
            selection(path, [row['instance_id'] for row in comparison['instances']], 'timed_out',
                      dropped_instances=dropped)
    return paths


from orienteering.plotting.style import plot_style

@plot_style
def run_plot(settings, stage, model_path, results_directory, plots_directory):
    """Run one of three plot groups, or all three through the plot alias.

    Missing optional saved methods are explicitly skipped. Stale results and
    corrupt inputs remain errors. No solving or inference is performed.
    """
    import copy
    groups = {
        'plot_instances': ('plot_instance', 'plot_exact', 'plot_grasp', 'plot_gat_exact'),
        'plot_instance_analytics': ('plot_node_importance',),
        'plot_elbow_no_peaks': ('plot_node_importance_no_peaks',),
        'plot_nodes_per_tmax': ('plot_node_importance_nodes_per_tmax',),
        'pruning_scatter': ('plot_pruning_scatter',),
        'plot_general_analytics': ('plot_score_boxplot', 'plot_runtime_boxplot',
                'plot_gap_runtime_scatter',
            'plot_importance_distribution', 'plot_average_importance', 'plot_route_retention'),
    }
    if stage == 'plot':
        return [path for group in PLOT_STAGES for path in run_plot(settings, group, model_path, results_directory, plots_directory)]
    if stage not in groups:
        raise ValueError('Choose plot_instances, plot_instance_analytics, plot_general_analytics, plot_elbow_no_peaks, plot_nodes_per_tmax, pruning_scatter, or plot.')
    split = settings['plotting'].get('split', 'testing')
    splits = ('training', 'testing') if split == 'both' else (split,)
    paths = []
    for split in splits:
        local = copy.deepcopy(settings)
        local['plotting']['split'] = split
        input_stage = 'plot'
        records, scenarios = load_input(local, input_stage, split)
        ids = {iid for iid, _ in scenarios}
        from orienteering.pipeline.files import find_result,result_directory,validate_row
        rows=[]
        for iid,instance in scenarios:
            path=find_result(result_directory(local,'plotting',split),iid)
            if path is None:raise ValueError('Missing saved plot result: '+iid)
            row=json.loads(path.read_text());validate_row(row,instance);rows.append(row)
        by_id = {row['instance_id']: row for row in rows}
        kinds = [item for kind in groups[stage] for item in
                 ([kind, *('plot_' + m for m in sorted({m for row in rows for m in row if m.startswith('grasp_')}))]
                  if kind == 'plot_grasp' else [kind])]
        for kind in kinds:
            required = {'plot_exact': {'exact'}, 'plot_grasp': {'grasp'},
                'plot_gat_exact': {'gat_exact'}, 'plot_node_importance': {'gat_exact'},
                'plot_node_importance_no_peaks': {'gat_exact'},
                'plot_node_importance_nodes_per_tmax': {'gat_exact'},
                'plot_importance_distribution': {'gat_exact'}, 'plot_average_importance': {'gat_exact'},
                'plot_route_retention': {'exact', 'gat_exact'},
                'plot_pruning_scatter': {'exact', 'gat_exact'},
                  'plot_gap_runtime_scatter': {'exact'}}.get(kind, set())
            if kind.startswith('plot_grasp_'):
                required = {kind.removeprefix('plot_')}
            from orienteering.plotting.timeouts import comparison_results, any_timed_out
            def available(iid):
                # Comparison plots also see saved timeout incumbents, not only completed results.
                if kind in COMPARISON_STAGES:
                    return set(comparison_results(by_id[iid]))
                return set(by_id[iid])
            eligible = {iid for iid in ids if kind == 'plot_instance' or
                (iid in by_id and (required <= available(iid)) and
                 (required or any(m in available(iid) for m in ('exact', 'grasp', 'gat_exact')) or any(m.startswith('grasp_') for m in available(iid))))}
            if kind == 'plot_gap_runtime_scatter':
                eligible = {iid for iid in eligible if any(
                    method == 'gat_exact' or method == 'grasp' or method.startswith('grasp_') for method in available(iid))}
            if kind == 'plot_pruning_scatter':
                eligible = {
                    iid for iid in eligible
                    if by_id[iid]['exact'].get('optimal', False)
                    and by_id[iid]['gat_exact'].get('removed_nodes') is not None
                    and not any_timed_out(by_id[iid])
                }
            if kind in COMPARISON_STAGES:
                # A timed-out Exact without an incumbent can still supply the ObjBound reference.
                eligible |= {iid for iid in ids if iid in by_id and any_timed_out(by_id[iid])
                             and comparison_results(by_id[iid])}
            if not eligible:
                print(f'[{stage}] {split}: skipping {kind}; no compatible saved observations.', flush=True)
                continue
            if eligible != ids:
                if kind == 'plot_pruning_scatter':
                    print(
                        f'[{stage}] {split}: {kind} uses {len(eligible)}/{len(ids)} completed instances; '
                        'timed-out or unproven Exact results skipped.',
                        flush=True,
                    )
                else:
                    print(
                        f'[{stage}] {split}: {kind} uses {len(eligible)}/{len(ids)} instances; missing saved methods skipped.',
                        flush=True,
                    )
            # Keep the public selection unchanged; restrict the loaded records
            # internally without reintroducing user-facing instance-ID settings.
            paths.extend(_render_plot_type(local, kind, model_path, results_directory, plots_directory, eligible))
    return paths
