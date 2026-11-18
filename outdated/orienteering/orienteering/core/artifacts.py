"""Atomic persistence, fingerprints and cross-stage artifact compatibility."""
from __future__ import annotations
from orienteering.solvers.methods import grasp_methods, label_method
import hashlib
import json
import os
import tempfile
from pathlib import Path
from orienteering.core.paths import resolve_path, same_path, portable_value, content_input_spec
from orienteering.core.config import configured_path
from orienteering.core.config import _grasp_settings, _configured_solvers
SCHEMA_VERSION = 3
IMPLEMENTATION_VERSION = 'consolidated-map-size-v3'

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def file_fingerprint(path):
    return hashlib.sha256(resolve_path(path).read_bytes()).hexdigest()

def atomic_json(path, value):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
            name = f.name
            json.dump(portable_value(value), f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)

def atomic_torch_save(value, path):
    import torch
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.pt')
    os.close(fd)
    try:
        torch.save(value, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def provenance(inputs, settings):
    return {
        'schema_version': SCHEMA_VERSION,
        'implementation_version': IMPLEMENTATION_VERSION,
        'inputs': fingerprint(inputs),
        'settings': fingerprint(settings),
    }

def require_provenance(saved, expected, label):
    if saved != expected:
        raise ValueError(f'{label} is stale or incompatible. Rerun its producing stage.')

def require_complete(expected, rows, label):
    ids = [r['instance_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(label + ': duplicate IDs.')
    missing = set(expected) - set(ids)
    extra = set(ids) - set(expected)
    if missing or extra:
        raise ValueError(f'{label}: missing={sorted(missing)}, unexpected={sorted(extra)}.')

def instance_payload(i):
    return {
        'vertices': [[n, list(x)] for n, x in i.vertices.items()],
        'scores': [[n, s] for n, s in i.scores.items()],
        'source': i.source,
        'sink': i.sink,
        'budget': i.budget,
    }

def solve_parameters(settings, split, index, instance):
    solvers = _configured_solvers(settings, split)
    g = _grasp_settings(settings, split)
    return {
        'implementation_version': 'map-size-inputs-v3',
        'instance': instance_payload(instance),
        'solvers': solvers,
        'grasp': {**g, 'seed': g['seed'] + index} if 'grasp' in solvers else None,
        **({'grasp_variants': {m: {**g, 'seed': g['seed'] + index}
             for m, g in grasp_methods(settings, split).items()
             if m != 'grasp' and m in solvers}} if any(m.startswith('grasp_') for m in solvers) else {}),
        'exact_solver': settings.get('exact_solver', {}) if 'exact' in solvers else None,
        'time_limit': settings.get('solver_time_limit_seconds'),
        'timeout_policy': settings.get('timeout_policy', 'exclude'),
    }

def manifest_signature(manifest, settings):
    inputs = {s: [{
        'instance_id': r['instance_id'],
        'sha256': file_fingerprint(r['path']),
        'metadata_sha256': file_fingerprint(str(r['path']) + '.meta.json') if resolve_path(str(r['path']) + '.meta.json').exists() else None,
    } for r in manifest[s]] for s in ('training', 'testing')}
    return provenance(
        inputs,
        {
            'map_size': settings['scenario']['map_size'],
            'budget_definition': 'tmax_times_map_size',
            'version': 3,
        },
    )

def validate_manifest(manifest, settings):
    if manifest.get('kind') == 'empty':
        return
    if manifest.get('input_schema') != 3 and manifest.get('kind') != 'generated':
        raise ValueError('Legacy input manifest. Run solve with the new settings.')
    require_provenance(manifest.get('provenance'), manifest_signature(manifest, settings), 'Input manifest')
    for split in ('training', 'testing'):
        ids = [r['instance_id'] for r in manifest[split]]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate IDs in {split}.')
    train = {str(resolve_path(r['path']).resolve()) for r in manifest['training']}
    test = {str(resolve_path(r['path']).resolve()) for r in manifest['testing']}
    if train & test:
        raise ValueError('Training and testing input paths overlap.')

def _same_solve_parameters_except_runtime(saved, expected):
    """Only a time-limit change is exempt from cache invalidation."""
    return isinstance(saved, dict) and isinstance(expected, dict) and ('time_limit' in saved) and ('time_limit' in expected) and ({key: value for key, value in saved.items() if key != 'time_limit'} == {key: value for key, value in expected.items() if key != 'time_limit'})

def _solver_timed_out(row, method):
    outcome = row.get('solver_outcomes', {}).get(method, {})
    result = row.get(method, {})
    return bool(outcome.get('timed_out') or result.get('timed_out') or outcome.get('status') in {'time_limit', 'time_limit_exceeded', 'timeout'} or (result.get('status') in {'time_limit', 'time_limit_exceeded', 'timeout'}))

def _solver_attempt_parameters(row, method):
    """Old files have one shared parameter record; new attempts override per solver."""
    return row.get('solver_parameters', {}).get(method, row.get('solve_parameters'))

def _runtime_retry_required(row, method, expected):
    attempted = _solver_attempt_parameters(row, method)
    return _solver_timed_out(row, method) and isinstance(attempted, dict) and (attempted.get('time_limit') != expected.get('time_limit'))

def _parameter_differences(saved, expected, prefix=''):
    """Explain compatibility mismatches without disabling validation."""
    if isinstance(saved, dict) and isinstance(expected, dict):
        differences = []
        for key in sorted(set(saved) | set(expected)):
            if not prefix and key == 'time_limit':
                continue
            path = f'{prefix}.{key}' if prefix else key
            if key not in saved:
                differences.append(f'{path}: missing in saved result; current={expected[key]!r}')
            elif key not in expected:
                differences.append(f'{path}: saved={saved[key]!r}; absent from current settings')
            else:
                differences.extend(_parameter_differences(saved[key], expected[key], path))
        return differences
    return [] if saved == expected else [f'{prefix or "parameters"}: saved={saved!r}; current={expected!r}']


def validate_solutions(rows, scenarios, records, settings, split, *, allow_runtime_retry=False, solve_indices=None):
    """Reuse non-timeout results across runtime changes without rewriting history.

    Downstream consumers reject changed-limit timeout outcomes until solve retries
    them. Only the solve-stage cache loader opts into allow_runtime_retry.
    """
    from orienteering.instances.data import validate_route
    indices = {record['instance_id']: index for index, record in enumerate(records)}
    instances = dict(scenarios)
    for row in rows:
        iid = row['instance_id']
        if iid not in indices or iid not in instances:
            raise ValueError('Training inputs must have matching solve-stage results. Run solve first.')
        expected = solve_parameters(settings, split, (solve_indices or indices)[iid], instances[iid])
        if row.get('schema_version') != SCHEMA_VERSION or not _same_solve_parameters_except_runtime(row.get('solve_parameters'), expected) or not same_path(row.get('instance_file', ''), records[indices[iid]]['path']):
            details = _parameter_differences(row.get('solve_parameters'), expected)
            if row.get('schema_version') != SCHEMA_VERSION:
                details.append(f"schema_version: saved={row.get('schema_version')!r}; current={SCHEMA_VERSION!r}")
            if not same_path(row.get('instance_file', ''), records[indices[iid]]['path']):
                details.append(f"instance_file: saved={row.get('instance_file')!r}; current={records[indices[iid]]['path']!r}")
            raise ValueError(f'Stale solver result: {iid}. Compatibility differences:\n  ' +
                             '\n  '.join(details or ['Unknown parameter-structure mismatch.']) +
                             '\nRestore the original solve settings or rerun solve if the change is intentional.')
        for method in expected['solvers']:
            if method not in row and method not in row.get('solver_outcomes', {}):
                continue
            attempted = _solver_attempt_parameters(row, method)
            if not _same_solve_parameters_except_runtime(attempted, expected):
                raise ValueError(f'Stale solver result: {iid}/{method}. Rerun solve.')
            if _runtime_retry_required(row, method, expected) and (not allow_runtime_retry):
                raise ValueError(f'Timed-out solver result has a different runtime limit: {iid}/{method}. Rerun solve to retry this solver.')
        for method in expected['solvers']:
            if method in row:
                validate_route(instances[iid], row[method]['route'], row[method]['score'])
                for candidate in row[method].get('best_solutions', []):
                    validate_route(instances[iid], candidate['route'], candidate['score'])
            incumbent = row.get('solver_outcomes', {}).get(method, {}).get('incumbent')
            if incumbent is not None:
                validate_route(instances[iid], incumbent['route'], incumbent['score'])
                for candidate in incumbent.get('best_solutions', []):
                    validate_route(instances[iid], candidate['route'], candidate['score'])

def dataset_signature(settings, manifest):
    from orienteering.instances.data import source_spec
    from orienteering.model.node_features import feature_config, extra_feature_names
    selected = manifest.get('training_selection')
    if selected is None:
        raise ValueError('No training selection inventory. Run train first.')
    directory = configured_path(settings['paths']['results']) / 'training'
    source = 'exact' if settings['solver_selection']['training_source'] == 'exact' else label_method(settings)
    signatures = {}
    for record in selected:
        iid = record['instance_id']
        row = json.loads(solution_file(configured_path(settings['paths']['results']), 'training', record, settings).read_text(encoding='utf-8'))
        result = {k: v for k, v in row.get(source, {}).items() if not k.startswith('gap_') and k not in {'reference_proven_optimal', 'zero_reference_policy'}}
        signatures[iid] = fingerprint({
            'parameters': row['solve_parameters'],
            **({'solver_attempt_parameters': row['solver_parameters'][source]} if source in row.get('solver_parameters', {}) else {}),
            'result': result,
            'outcome': row.get('solver_outcomes', {}).get(source),
            'input_sha256': file_fingerprint(record['path']),
        })
    return provenance(
        signatures,
        {
            **({'node_feature_settings': feature_config(settings['gat'].get('features'))}
               if extra_feature_names(settings['gat'].get('features')) else {}),
            'source': source,
            'input': content_input_spec(source_spec(settings, 'train')),
            'map_size': settings['scenario']['map_size'],
            'grasp': grasp_methods(settings, 'training')[label_method(settings)],
            'version': 3,
        },
    )

def validate_dataset_file(settings, path):
    manifest = json.loads(configured_path(settings['paths']['scenario_manifest']).read_text(encoding='utf-8'))
    validate_manifest(manifest, settings)
    sidecar = json.loads(resolve_path(str(path) + '.meta.json').read_text(encoding='utf-8'))
    require_provenance(sidecar.get('provenance'), dataset_signature(settings, manifest), 'Training dataset')
    if sidecar.get('sha256') != file_fingerprint(path):
        raise ValueError('Dataset content changed. Rerun train.')
    return sidecar

def solution_file(results_directory, split, record, settings, *, instance=None, for_write=False):
    """All new writes are grouped; old flat results remain readable as a fallback."""
    from orienteering.instances.data import load_instance, instance_group_directory
    iid = record['instance_id']
    source = record.get('path', record.get('instance_file'))
    if instance is None:
        instance = load_instance(source)
    directory = Path(results_directory) / split
    grouped = instance_group_directory(directory, instance, settings['scenario']['map_size'], source) / (iid + '.json')
    if for_write or grouped.exists():
        return grouped
    legacy = directory / (iid + '.json')
    return legacy if legacy.exists() else grouped
