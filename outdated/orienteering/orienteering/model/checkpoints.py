"""Deterministic checkpoint names and explicit parameter-based selection."""
from __future__ import annotations
from decimal import Decimal
import json
from pathlib import Path


def _number(value):
    value = Decimal(str(value))
    if not value.is_finite() or value <= 0:
        raise ValueError('Model n, Tmax and training count must be positive and finite.')
    return format(value.normalize(), 'f')


def canonical_selection(selection):
    if set(selection) != {'n', 'tmax', 'training_count'}:
        raise ValueError('Model selection requires n, tmax and training_count together.')
    ns, ratios = selection['n'], selection['tmax']
    if not isinstance(ns, (list, tuple)) or not ns or not isinstance(ratios, (list, tuple)) or not ratios:
        raise ValueError('Model n and tmax must be nonempty lists.')
    if any(isinstance(n, bool) or int(n) != n or n <= 0 for n in ns):
        raise ValueError('Model n values must be positive integers.')
    count = selection['training_count']
    if isinstance(count, bool) or int(count) != count or count <= 0:
        raise ValueError('Model training_count must be a positive integer.')
    return {'n': sorted(set(int(n) for n in ns)),
            'tmax': sorted(set(_number(r) for r in ratios), key=Decimal),
            'training_count': int(count)}


def selection_from_examples(examples):
    if not examples:
        raise ValueError('Cannot name a model without eligible training examples.')
    # Feature 8 is budget/map_size, i.e. the actual Tmax ratio, not a folder label.
    return canonical_selection({
        'n': [len(example['node_ids']) for example in examples],
        'tmax': [example['features'][0][8] for example in examples],
        'training_count': len({example['instance_id'] for example in examples}),
    })


def checkpoint_path(directory, selection):
    selected = canonical_selection(selection)
    ns = '-'.join(map(str, selected['n']))
    ratios = '-'.join(selected['tmax'])
    return Path(directory) / f"gat_n_{ns}_tmax_{ratios}_train_{selected['training_count']}.pt"


def resolve_checkpoint(legacy_path, selection=None):
    legacy_path = Path(legacy_path)
    if selection is not None:
        path = checkpoint_path(legacy_path.parent, selection)
        if not path.is_file():
            raise FileNotFoundError(f'No saved model matches these parameters: {path}')
        return path
    pointer = legacy_path.parent / 'active_model.json'
    if pointer.is_file():
        selected = json.loads(pointer.read_text(encoding='utf-8'))['selection']
        path = checkpoint_path(legacy_path.parent, selected)
        if not path.is_file():
            raise FileNotFoundError(f'Active checkpoint is missing: {path}')
        return path
    return legacy_path  # Older gat_model.pt remains readable through existing checks.
