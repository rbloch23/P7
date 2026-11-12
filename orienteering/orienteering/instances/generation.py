"""Map-size-only instance generation and generation inventories; no input filtering."""
from __future__ import annotations
from orienteering.core.paths import stored_path
import random
from pathlib import Path
from itertools import product
from orienteering.core.config import configured_path
from orienteering.core.artifacts import atomic_json, SCHEMA_VERSION
from orienteering.instances.data import group_directory

def generate_orienteering_instance(filename, n_nodes, map_size=100.0, seed=None, tmax=None):
    rng = random.Random(seed)
    source = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    sink = (rng.uniform(0, map_size), rng.uniform(0, map_size))
    intermediate = [(rng.uniform(0, map_size), rng.uniform(0, map_size), rng.uniform(5, 15)) for _ in range(n_nodes - 2)]
    nodes = [(*source, 0.0), *intermediate, (*sink, 0.0)]
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        f.write(f'{tmax * map_size:.12f}\t1\n')
        for x, y, score in nodes:
            f.write(f'{x:.12f}\t{y:.12f}\t{score:.12f}\n')
    from orienteering.core.artifacts import atomic_json
    atomic_json(
        str(path) + '.meta.json',
        {
            'budget_definition': 'tmax_times_map_size',
            'map_size': map_size,
            'tmax': tmax,
            'n': n_nodes,
            'seed': seed,
        },
    )
    return path

def generate_scenarios(directory, count, node_count, tmax_ratio, map_size, seed, prefix):
    destination = group_directory(directory, node_count, tmax_ratio)
    destination.mkdir(parents=True, exist_ok=True)
    return [generate_orienteering_instance(
        destination / f'{prefix}_n{node_count}_tmax_{tmax_ratio!r}_{number:04d}.txt',
        node_count,
        map_size,
        seed + number,
        tmax_ratio,
    ) for number in range(1, count + 1)]

def generate_scenario_groups(directory, count, node_counts, tmax_ratios, map_size, seed, prefix):
    paths = []
    for index, (n, ratio) in enumerate(product(node_counts, tmax_ratios)):
        paths.extend(generate_scenarios(
            directory,
            count,
            n,
            ratio,
            map_size,
            seed + index * max(count, 1),
            prefix,
        ))
    return paths

def _scenario_sets(settings):
    g = settings['_public']['generation']
    return (g['node_counts'], g['tmax_ratios'])

def _run_scenario_stage(settings, manifest_path):
    from orienteering.core.artifacts import manifest_signature
    g = settings['_public']['generation']
    manifest = {'training': [], 'testing': [], 'schema_version': SCHEMA_VERSION, 'kind': 'generated'}
    for split, offset in [('training', 0), ('testing', 1000000)]:
        paths = generate_scenario_groups(
            configured_path(g[split + '_directory']),
            g[split + '_count'],
            g['node_counts'],
            g['tmax_ratios'],
            settings['scenario']['map_size'],
            g['seed'] + offset,
            'train' if split == 'training' else 'test',
        )
        manifest[split] = [{'instance_id': p.stem, 'path': stored_path(p)} for p in paths]
    manifest['provenance'] = manifest_signature(manifest, settings)
    atomic_json(str(manifest_path) + '.generated.json', manifest)
    return manifest
