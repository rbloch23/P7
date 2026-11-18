"""Evaluation input selection and saved-result validation independent of solve settings."""
from orienteering.core.artifacts import fingerprint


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


def validate_saved(rows,scenarios,records):
    from orienteering.pipeline.files import validate_row
    instances=dict(scenarios)
    for row in rows:validate_row(row,instances[row['instance_id']])


def load_evaluation_inputs(settings,results_directory):
    from orienteering.pipeline.files import read_selected
    return read_selected(settings,'evaluation','testing')
