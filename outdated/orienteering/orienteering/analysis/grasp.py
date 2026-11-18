"""Cumulative GRASP quality, solution-count and visited-node analysis with trajectory caching."""
from __future__ import annotations
from orienteering.core.paths import same_path
import math
from pathlib import Path
import json, os, tempfile
from orienteering.core.artifacts import atomic_json, IMPLEMENTATION_VERSION, SCHEMA_VERSION
from orienteering.instances.data import instance_group_directory
from orienteering.pipeline.runner import _load_solved_instances
from orienteering.core.config import _grasp_settings
from orienteering.solvers.grasp import run_grasp_with_unique_solutions

def _rank_score(solutions: list[dict], iteration_count: int, rank: int) -> float | None:
    available = sorted(
        (solution['score'] for solution in solutions if solution['iteration'] <= iteration_count),
        reverse=True,
    )
    return available[rank - 1] if len(available) >= rank else None

def _score_as_percent_of_reference(score: float, reference_score: float) -> float:
    if reference_score == 0:
        if score == 0:
            return 100.0
        raise ValueError('A positive GRASP score cannot be compared with a zero reference score.')
    return 100.0 * score / reference_score

def build_grasp_iteration_analysis(instances: list[dict], iteration_counts: list[int], k_values: list[int]) -> dict:
    """Aggregate kth-best unique solution quality, reporting missing ranks explicitly."""
    rows = []
    for instance in instances:
        solutions = instance['unique_solutions']
        exact = instance.get('exact')
        reference_method = 'exact' if exact is not None else 'grasp'
        reference_score = exact['score'] if exact is not None else max((solution['score'] for solution in solutions), default=0.0)
        rows.append({
            'instance_id': instance['instance_id'],
            'reference_method': reference_method,
            'reference_score': reference_score,
            'unique_solutions': solutions,
        })
    series = []
    for k in k_values:
        for iteration_count in iteration_counts:
            ranked_scores = [_rank_score(row['unique_solutions'], iteration_count, k) for row in rows]
            values = [_score_as_percent_of_reference(score, row['reference_score']) for row, score in zip(rows, ranked_scores) if score is not None]
            series.append({
                'iterations': iteration_count,
                'k': k,
                'mean_1_minus_gap_percent': sum(values) / len(values) if values else None,
                'mean_quality_including_missing_as_zero': sum(values) / len(rows) if rows else None,
                'attempted_instance_count': len(rows),
                'missing_rank_policy': 'exclude_from_conditional_mean; zero_in_unconditional_mean',
                'instance_count': len(values),
                'missing_rank_count': sum((score is None for score in ranked_scores)),
            })
    return {
        'metric': '100 * kth_best_unique_grasp_score / reference_score',
        'iteration_counts': iteration_counts,
        'k_values': k_values,
        'instances': [{
            'instance_id': row['instance_id'],
            'reference_method': row['reference_method'],
            'reference_score': row['reference_score'],
            'unique_solution_count': len(row['unique_solutions']),
        } for row in rows],
        'series': series,
    }

def plot_grasp_iteration_analysis(analysis: dict, output_path: str | Path) -> Path:
    """Save the mean kth-best solution quality plot and return its path."""
    import matplotlib.pyplot as plt
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis['iteration_counts']:
        values_by_k = {row['k']: row['mean_1_minus_gap_percent'] for row in analysis['series'] if row['iterations'] == iteration_count}
        values = [math.nan if values_by_k.get(k) is None else values_by_k[k] for k in analysis['k_values']]
        axes.plot(analysis['k_values'], values, marker='o', label=f'{iteration_count} GRASP iterations')
    axes.set_xlabel('k (rank of unique GRASP solution)')
    axes.set_ylabel('1 - gap (%)')
    axes.set_title('GRASP unique-solution quality by iteration count')
    axes.set_xticks(analysis['k_values'])
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination

def build_grasp_solution_count_analysis(instances: list[dict], iteration_counts: list[int], k_values: list[int]) -> dict:
    """Calculate the percentage of instances with at least k solutions."""
    series = []
    instance_count = len(instances)
    for iteration_count in iteration_counts:
        counts = [sum((solution['iteration'] <= iteration_count for solution in instance['unique_solutions'])) for instance in instances]
        for k in k_values:
            found_count = sum((count >= k for count in counts))
            series.append({
                'iterations': iteration_count,
                'k': k,
                'instance_percentage': 100.0 * found_count / instance_count if instance_count else None,
                'instance_count': instance_count,
            })
    return {
        'metric': 'percentage of instances with at least k unique solutions',
        'iteration_counts': iteration_counts,
        'k_values': k_values,
        'series': series,
    }

def plot_grasp_solution_count_analysis(analysis: dict, output_path: str | Path) -> Path:
    """Plot the percentage of instances reaching each solution count."""
    import matplotlib.pyplot as plt
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis['iteration_counts']:
        values = [row['instance_percentage'] for row in analysis['series'] if row['iterations'] == iteration_count]
        axes.plot(analysis['k_values'], values, marker='o', label=f'{iteration_count} GRASP iterations')
    axes.set_xlabel('k (minimum number of unique solutions)')
    axes.set_ylabel('Instances with at least k solutions (%)')
    axes.set_title('GRASP unique-solution coverage by iteration count')
    axes.set_xticks(analysis['k_values'])
    axes.set_ylim(0.0, 100.0)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination

def build_grasp_visited_points_analysis(instances: list[dict], iteration_counts: list[int] | None=None) -> dict:
    """Aggregate visited-point indices relative to each instance's best route."""
    k_values = list(range(1, 11))
    iteration_counts = iteration_counts or [None]
    series = []
    for iteration_count in iteration_counts:
        for k in k_values:
            visited_indices = []
            for instance in instances:
                all_solutions = instance['unique_solutions']
                best_solution = max(all_solutions, key=lambda solution: solution['score'], default=None)
                best_solution_node_count = len(set(best_solution['route'])) if best_solution else 0
                available_solutions = [solution for solution in all_solutions if iteration_count is None or solution.get('iteration', 0) <= iteration_count]
                best_solutions = sorted(available_solutions, key=lambda solution: solution['score'], reverse=True)[:k]
                visited_points = {point for solution in best_solutions for point in solution['route']}
                if best_solution_node_count:
                    visited_indices.append(100.0 * len(visited_points) / best_solution_node_count)
            series.append({
                'iterations': iteration_count,
                'k': k,
                'mean_visited_point_index': sum(visited_indices) / len(visited_indices) if visited_indices else None,
                'instance_count': len(visited_indices),
            })
    first_iteration_series = [row['mean_visited_point_index'] for row in series if row['iterations'] == iteration_counts[0]]
    return {
        'iteration_counts': iteration_counts,
        'k_values': k_values,
        'series': series,
        'mean_visited_point_index': first_iteration_series,
        'instance_count': len(instances),
    }

def plot_grasp_visited_points_analysis(instances: list[dict], output_path: str | Path, iteration_counts: list[int] | None=None) -> Path:
    """Plot one mean cumulative visited-point index curve per iteration count."""
    import matplotlib.pyplot as plt
    analysis = build_grasp_visited_points_analysis(instances, iteration_counts)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    for iteration_count in analysis['iteration_counts']:
        values = [math.nan if row['mean_visited_point_index'] is None else row['mean_visited_point_index'] for row in analysis['series'] if row['iterations'] == iteration_count]
        axes.plot(
            analysis['k_values'],
            values,
            marker='o',
            label='All available iterations' if iteration_count is None else f'{iteration_count} GRASP iterations',
        )
    axes.set_xlabel('k (number of best unique GRASP solutions)')
    axes.set_ylabel('Mean visited-point index (%)')
    axes.set_title('Distinct visited points across k best GRASP solutions')
    axes.set_xticks(analysis['k_values'])
    finite_values = [row['mean_visited_point_index'] for row in analysis['series'] if row['mean_visited_point_index'] is not None]
    minimum = min(finite_values, default=0.0)
    maximum = max(finite_values, default=100.0)
    axes.set_ylim(max(0.0, minimum * 0.95), max(100.0, maximum) * 1.05)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination

def _run_grasp_analysis_stage(settings: dict, manifest: dict, results_directory: Path, plots_directory: Path, visited_points_only: bool=False, count_only: bool=False) -> Path:
    """Run one cumulative GRASP trajectory per instance and plot requested ranks."""
    analysis_settings = settings['grasp_analysis']
    stage_name = 'grasp_count' if count_only else 'grasp_test' if visited_points_only else 'grasp_analysis'
    split_name = analysis_settings['split']
    iteration_counts = sorted(analysis_settings['iterations'])
    k_values = sorted(analysis_settings['k_values'])
    max_iterations = iteration_counts[-1]
    grasp_settings = _grasp_settings(settings, split_name)
    from orienteering.instances.data import load_input
    from orienteering.core.paths import scenario_group
    from collections import defaultdict
    records, all_scenarios = load_input(settings, 'analysis', split_name)
    scenario_settings = settings['scenario']
    scenarios = all_scenarios
    if not scenarios:
        raise ValueError(f'grasp_analysis selection produced no scenarios from the {split_name!r} split.')
    scenario_paths = {record['instance_id']: record['path'] for record in records}
    split_indices = {instance_id: index for index, (instance_id, _) in enumerate(all_scenarios)}
    solved_by_id = {solved['instance_id']: solved for solved in _load_solved_instances(results_directory, split_name)}
    cache_directory = results_directory / 'grasp_iteration_analysis' / split_name
    cache_directory.mkdir(parents=True, exist_ok=True)
    instances = []
    for instance_id, instance in scenarios:
        index = split_indices[instance_id]
        seed = grasp_settings['seed'] + index
        parameters = {
            'implementation_version': IMPLEMENTATION_VERSION,
            'instance_file': scenario_paths[instance_id],
            'instance': {
                            'vertices': [[node, list(coordinates)] for node, coordinates in instance.vertices.items()],
                            'scores': [[node, score] for node, score in instance.scores.items()],
                            'source': instance.source,
                            'sink': instance.sink,
                            'budget': instance.budget,
                        },
            'alpha': grasp_settings['alpha'],
            'seed': seed,
        }
        instance_cache_directory = instance_group_directory(
            cache_directory,
            instance,
            settings['scenario']['map_size'],
            scenario_paths[instance_id],
        )
        instance_cache_directory.mkdir(parents=True, exist_ok=True)
        cache_path = instance_cache_directory / f'{instance_id}.json'
        cached = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else None
        if cached is not None and {k: v for k, v in cached.get('parameters', {}).items() if k != 'instance_file'} == {k: v for k, v in parameters.items() if k != 'instance_file'} and (cached.get('completed_iterations', 0) >= max_iterations):
            unique_solutions = cached['unique_solutions']
            print(
                f"[{stage_name}] Reusing {instance_id} trajectory through {cached['completed_iterations']} iterations.",
                flush=True,
            )
        else:
            print(
                f'[{stage_name}] Running {max_iterations} iterations for instance {index + 1}/{len(scenarios)}: {instance_id}',
                flush=True,
            )
            grasp_result = run_grasp_with_unique_solutions(
                instance,
                max_iterations,
                grasp_settings['alpha'],
                1,
                seed,
            )
            unique_solutions = grasp_result[-1]
            cache_data = {
                'parameters': parameters,
                'completed_iterations': max_iterations,
                'unique_solutions': unique_solutions,
            }
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                dir=instance_cache_directory,
                prefix=f'.{instance_id}.',
                suffix='.tmp',
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(json.dumps(cache_data, indent=2))
            os.replace(temporary_path, cache_path)
        saved_result = solved_by_id.get(instance_id, {})
        saved_parameters = saved_result.get('solve_parameters', {})
        exact_result = saved_result.get('exact') if saved_result.get('schema_version') == SCHEMA_VERSION and same_path(saved_result.get('instance_file', ''), scenario_paths[instance_id]) and (saved_parameters.get('instance') == parameters['instance']) else None
        instances.append({
            'instance_id': instance_id,
            'unique_solutions': unique_solutions,
            'exact': exact_result,
            'node_count': len(instance.vertices),
        })
    grouped = defaultdict(list)
    by_id = dict(scenarios)
    for row in instances:
        grouped[scenario_group(by_id[row['instance_id']], scenario_settings['map_size'])].append(row)
    plot_paths = []
    for group, group_instances in sorted(grouped.items()):
        kind = 'grasp_solution_count' if count_only else 'grasp_visited_points' if visited_points_only else 'grasp_iteration_analysis'
        plot_path = plots_directory / split_name / group / (kind + '.png')
        analysis_path = results_directory / kind / split_name / group / 'analysis.json'
        if count_only:
            analysis = build_grasp_solution_count_analysis(group_instances, iteration_counts, k_values)
            plot_grasp_solution_count_analysis(analysis, plot_path)
        elif visited_points_only:
            analysis = build_grasp_visited_points_analysis(group_instances, iteration_counts)
            plot_grasp_visited_points_analysis(group_instances, plot_path, iteration_counts)
        else:
            analysis = build_grasp_iteration_analysis(group_instances, iteration_counts, k_values)
            plot_grasp_iteration_analysis(analysis, plot_path)
        atomic_json(analysis_path, analysis)
        print(f'[{stage_name}] Saved plot to {plot_path} and data to {analysis_path}.', flush=True)
        plot_paths.append(plot_path)
    return plot_paths
