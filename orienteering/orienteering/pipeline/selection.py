"""Evaluation input selection and saved-result validation independent of solve settings."""
from copy import deepcopy
import warnings
from orienteering.core.artifacts import SCHEMA_VERSION, fingerprint, require_complete
from orienteering.core.paths import same_path
from orienteering.instances.data import load_input, validate_route


def instance_signature(instance):
    return fingerprint({'vertices': sorted(instance.vertices.items()), 'scores': sorted(instance.scores.items()),
                        'source': instance.source, 'sink': instance.sink, 'budget': instance.budget})


def evaluation_methods(settings, rows):
    available = sorted({method for row in rows for method in
                        set(row.get('solver_outcomes', {})) | set(row.get('solve_parameters', {}).get('solvers', []))
                        if method.startswith('grasp_')})
    result = []
    for method in settings['solver_selection']['evaluation']:
        result.extend(['grasp', *available] if method == 'grasp' else [method])
    return list(dict.fromkeys(result))


def validate_saved(rows, scenarios, records):
    """Validate saved provenance against its own solve snapshot, not today's solve config."""
    require_complete([iid for iid, _ in scenarios], rows, 'Evaluation saved results')
    instances = dict(scenarios)
    by_id = {record['instance_id']: record for record in records}
    for row in rows:
        iid = row['instance_id']
        if iid not in instances or row.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('Invalid evaluation result schema or instance: ' + iid)
        if not same_path(row.get('instance_file', ''), by_id[iid]['path']):
            raise ValueError('Saved result belongs to a different instance file: ' + iid)
        signature = row.get('instance_content_signature')
        if signature is not None and signature != instance_signature(instances[iid]):
            raise ValueError('Instance contents changed since solving: ' + iid)
        if signature is None:
            warnings.warn('Legacy result has no instance-content signature; validating routes and saved solve snapshots: ' + iid,
                          UserWarning, stacklevel=2)
        snapshot = row.get('solve_parameters')
        if not isinstance(snapshot, dict):
            raise ValueError('Missing saved solve parameters: ' + iid)
        for method in snapshot.get('solvers', []):
            if method not in row and method not in row.get('solver_outcomes', {}):
                raise ValueError('Missing saved solver outcome: ' + iid + '/' + method)
            attempted = row.get('solver_parameters', {}).get(method, snapshot)
            a, b = deepcopy(attempted), deepcopy(snapshot)
            a.pop('time_limit', None); b.pop('time_limit', None)
            if a != b:
                raise ValueError('Inconsistent saved solver parameters: ' + iid + '/' + method)
            candidates = []
            if method in row:
                candidates.append(row[method]); candidates.extend(row[method].get('best_solutions', []))
            incumbent = row.get('solver_outcomes', {}).get(method, {}).get('incumbent')
            if incumbent:
                candidates.append(incumbent); candidates.extend(incumbent.get('best_solutions', []))
            for candidate in candidates:
                validate_route(instances[iid], candidate['route'], candidate['score'])


def load_evaluation_inputs(settings, results_directory):
    from orienteering.pipeline.runner import _load_solved_instances
    records, scenarios = load_input(settings, 'evaluate', 'testing')
    ids = [r['instance_id'] for r in records]
    if not ids:
        raise ValueError('Evaluation input selection contains no instances.')
    if len(set(ids)) != len(ids):
        raise ValueError('Evaluation filenames must have unique stems; duplicate instance IDs found.')
    rows = _load_solved_instances(results_directory, 'testing', set(ids))
    if len({r['instance_id'] for r in rows}) != len(rows):
        raise ValueError('Multiple saved results found for an evaluation instance.')
    validate_saved(rows, scenarios, records)
    return records, scenarios, rows
