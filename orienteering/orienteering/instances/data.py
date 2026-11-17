"""Instance types, text loading, route metrics, validation and stage-time input selection."""
from __future__ import annotations
from orienteering.core.paths import resolve_path, stored_path
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from math import dist
import math
import json
from orienteering.core.config import configured_path

@dataclass(frozen=True)
class Instance:
    vertices: dict[int, tuple[float, float]]
    scores: dict[int, float]
    sink: int
    source: int
    budget: float

def load_instance(filename: str | Path) -> Instance:
    """Load an instance and normalize its node IDs to 1..n.

    The first node is always the source (node 1), and the last node is always
    the sink (node n). The first line contains ``budget``.
    """
    path = resolve_path(filename)
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    budget = float(lines[0].split()[0])
    vertices: dict[int, tuple[float, float]] = {}
    scores: dict[int, float] = {}
    for node, line in enumerate(lines[1:], start=1):
        x, y, score = map(float, line.split())
        vertices[node] = (x, y)
        scores[node] = score
    instance = Instance(vertices=vertices, scores=scores, sink=len(vertices), source=1, budget=budget)
    return instance

def route_length(route: list[int], vertices: Mapping[int, tuple[float, float]]) -> float:
    return sum((dist(vertices[a], vertices[b]) for a, b in zip(route, route[1:])))

def route_score(route: list[int], scores: Mapping[int, float], sink: int, source: int) -> float:
    return sum((scores[node] for node in set(route) if node not in {sink, source}))

class InfeasibleInstanceError(ValueError):
    """The mandatory source-to-sink route exceeds the budget."""

@dataclass(frozen=True)
class RouteMetrics:
    score: float
    length: float
    remaining_budget: float


def validate_route(instance, route, score=None):
    if not route or route[0] != instance.source or route[-1] != instance.sink:
        raise ValueError('Invalid route endpoints.')
    if len(set(route)) != len(route) or not set(route) <= set(instance.vertices):
        raise ValueError('Repeated or unknown route nodes.')
    length = route_length(route, instance.vertices)
    actual = route_score(route, instance.scores, instance.sink, instance.source)
    if length > instance.budget + 1e-07:
        raise ValueError('Route exceeds budget.')
    if score is not None and (not math.isclose(actual, score, rel_tol=1e-08, abs_tol=1e-07)):
        raise ValueError('Reported score differs from route score.')
    return RouteMetrics(actual, length, instance.budget - length)

def load_scenario_files(directory):
    path = Path(directory)
    return sorted(path.rglob('*.txt'))

def load_scenarios(files):
    return [(Path(path).stem, load_instance(path)) for path in files]


def source_spec(settings, stage, split='training'):
    public = settings['_public']
    if stage == 'plot':
        return public.get('plotting', {}).get('input', {'mode': 'grid'})
    if stage == 'analysis':
        return public.get('analysis', {}).get('input', public['solve'][split].get('input', {'mode': 'grid'}))
    if stage == 'evaluate':
        return public.get('evaluation', {}).get('input', {'mode': 'grid'})
    if stage == 'train':
        return public['train'].get('input', public['solve']['training'].get('input', {'mode': 'grid'}))
    return public['solve'][split].get('input', {'mode': 'grid'})

def load_input(settings, stage, split='training'):
    """Load the selected folder or n/Tmax grid, preserving sorted file order."""
    selection = source_spec(settings, stage, split)
    default_directory = settings['_public']['generation'][split + '_directory']
    mode = selection.get('mode', 'grid')
    if mode not in {'grid', 'folder', 'files'}:
        raise ValueError('Input mode must be grid, folder or files.')
    directory = configured_path(selection.get('directory', default_directory))
    if mode == 'files':
        files = selection.get('files', [])
        if not isinstance(files, list) or not files:
            raise ValueError('files mode requires a nonempty files list.')
        paths = sorted({configured_path(path) for path in files})
        if any(not path.is_file() or path.suffix != '.txt' for path in paths):
            raise ValueError('Every selected instance must be an existing .txt file.')
    else:
        paths = sorted(directory.rglob('*.txt'))
    map_size = settings['scenario']['map_size']
    records, instances = [], []

    for path in paths:
        instance = load_instance(path)
        if selection.get('mode', 'grid') == 'grid':
            node_counts = selection.get('n', [])
            tmax_ratios = selection.get('tmax', [])
            if node_counts and len(instance.vertices) not in node_counts:
                continue
            if tmax_ratios and not any(
                math.isclose(instance.budget, ratio * map_size,
                             rel_tol=1e-9, abs_tol=0.00500001)
                for ratio in tmax_ratios
            ):
                continue
        records.append({'instance_id': path.stem, 'path': stored_path(path)})
        instances.append((path.stem, instance))

    return records, instances

def _load_scenario_manifest(manifest_path):
    path = resolve_path(manifest_path)
    if not path.exists():
        return {'training': [], 'testing': [], 'kind': 'empty'}
    return json.loads(path.read_text(encoding='utf-8'))

def _load_scenarios(records):
    return [(r['instance_id'], instance) for r, (_, instance) in zip(records, load_scenarios([Path(r['path']) for r in records]))]

def group_directory(directory, node_count, tmax_ratio):
    """Canonical grid folders, e.g. tmax_2/n_50; equivalent ratios share a name."""
    from decimal import Decimal
    label = format(Decimal(str(tmax_ratio)), 'f')
    if '.' in label:
        label = label.rstrip('0').rstrip('.')
    return Path(directory) / f'tmax_{label}' / f'n_{node_count}'

def instance_group_directory(directory, instance, map_size, source_path=None):
    """Group an instance by its actual budget ratio and node count."""
    return group_directory(directory, len(instance.vertices), instance.budget / map_size)
