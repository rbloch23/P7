"""GAT training with positive-weighted binary cross-entropy and compatible stage orchestration."""
from __future__ import annotations
import json
import random
from datetime import datetime, timezone
from pathlib import Path
import math
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch
    from torch import nn
    from orienteering.model.network import GraphAttentionNetwork
from orienteering.model.graphs import EDGE_FEATURE_NAMES, FEATURE_NAMES, node_feature_names
from orienteering.model.node_features import feature_config
from orienteering.core.artifacts import atomic_json, atomic_torch_save, SCHEMA_VERSION, fingerprint

def _example_tensors(example: dict) -> tuple[torch.Tensor, ...]:
    """Convert a graph once, supporting compact complete-graph examples."""
    import torch
    if isinstance(example, tuple):
        return example
    features = torch.tensor(example['features'], dtype=torch.float32)
    edge_index = torch.tensor(
        example['edges'] if 'edges' in example else [[i, j] for i in range(len(example['node_ids'])) for j in range(len(example['node_ids']))],
        dtype=torch.long,
    ).t().contiguous()
    edge_features = torch.tensor(example['edge_features'], dtype=torch.float32)
    labels = torch.tensor(example['labels'], dtype=torch.float32)
    n = len(example['node_ids'])
    return (features, edge_index, edge_features, labels)

def _validation_loss(model: GraphAttentionNetwork, examples: list[dict], loss_function: nn.Module) -> float:
    """Mean graph validation loss using the same positive weighting as training."""
    import torch
    losses = []
    model.eval()
    with torch.no_grad():
        for example in examples:
            features, edge_index, edge_features, labels = _example_tensors(example)
            losses.append(loss_function(model(features, edge_index, edge_features), labels).item())
    if not losses:
        raise ValueError('Validation requires at least one graph.')
    return sum(losses) / len(losses)

def train_gat(examples: list[dict], gat_settings: dict, training_source: str, k: int, selected_instance_ids: list[str], dataset_path: str | Path, model_path: str | Path, metadata_path: str | Path, artifact_provenance: dict | None=None) -> dict:
    """Train with positive-weighted BCE, instance-disjoint validation and early stopping."""
    feature_settings = feature_config(gat_settings.get('features'))
    feature_names = node_feature_names(feature_settings)
    if not examples or any(example.get('feature_names') != feature_names or
                           feature_config(example.get('feature_settings')) != feature_settings or
                           any(len(row) != len(feature_names) for row in example['features'])
                           for example in examples):
        raise ValueError('Training feature settings/schema mismatch. Rebuild the dataset with train.')
    positive_weight = _positive_weight(gat_settings)
    patience = gat_settings.get('patience', 20)
    min_delta = gat_settings.get('min_delta', 0.0001)
    validation_fraction = gat_settings.get('validation_fraction', 0.2)
    instance_ids = sorted({example['instance_id'] for example in examples})
    random.Random(gat_settings['seed']).shuffle(instance_ids)
    validation_count = max(1, round(len(instance_ids) * validation_fraction))
    validation_count = min(validation_count, len(instance_ids) - 1)
    validation_ids = set(instance_ids[:validation_count])
    training_examples = [example for example in examples if example['instance_id'] not in validation_ids]
    validation_examples = [example for example in examples if example['instance_id'] in validation_ids]
    import torch
    from orienteering.model.network import GraphAttentionNetwork
    dataset_file = Path(dataset_path)
    from orienteering.model.checkpoints import selection_from_examples, checkpoint_path
    model_selection = selection_from_examples(examples)
    model_file = checkpoint_path(Path(model_path).parent, model_selection)
    metadata_file = model_file.with_suffix('.metadata.json')
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(dataset_file, examples)
    torch.manual_seed(gat_settings['seed'])
    max_node_count = max((example.get('max_node_count', 100) for example in examples), default=100)
    model = GraphAttentionNetwork(
        input_channels=len(feature_names),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=gat_settings['hidden_channels'],
        heads=gat_settings.get('heads', 4),
        dropout=gat_settings['dropout'],
        negative_slope=gat_settings['negative_slope'],
        max_node_count=max_node_count,
    )
    map_sizes = {example.get('map_size') for example in examples}
    coordinate_scale = next(iter(map_sizes))
    tensor_cache = {id(example): _example_tensors(example) for example in examples}
    validation_tensors = [tensor_cache[id(example)] for example in validation_examples]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=gat_settings['learning_rate'],
        weight_decay=gat_settings['weight_decay'],
    )
    loss_function = _make_loss_function(gat_settings)
    print(
        f'[train] Positive-weighted BCEWithLogitsLoss: pos_weight={positive_weight:g}; validation uses the same loss.',
        flush=True,
    )
    epoch_losses = []
    validation_losses = []
    epochs = gat_settings['epochs']
    progress_interval = max(1, epochs // 10)
    best_validation_loss = float('inf')
    best_state_dict = None
    epochs_without_improvement = 0
    epochs_trained = 0
    for epoch in range(epochs):
        example_losses = []
        model.train()
        for example in training_examples:
            features, edge_index, edge_features, labels = tensor_cache[id(example)]
            optimizer.zero_grad()
            logits = model(features, edge_index, edge_features)
            loss = loss_function(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Training loss became non-finite; checkpoint not saved.')
            loss.backward()
            optimizer.step()
            example_losses.append(loss.item())
        epoch_losses.append(sum(example_losses) / len(example_losses))
        validation_loss = _validation_loss(model, validation_tensors, loss_function)
        if not math.isfinite(validation_loss):
            raise RuntimeError('Validation loss became non-finite; checkpoint not saved.')
        validation_losses.append(validation_loss)
        epochs_trained = epoch + 1
        if validation_loss < best_validation_loss - min_delta:
            best_validation_loss = validation_loss
            best_state_dict = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_trained % progress_interval == 0 or epochs_trained == epochs or epochs_without_improvement >= patience:
            print(
                f'[train] Epoch {epochs_trained}/{epochs}, loss={epoch_losses[-1]:.6f}, val_loss={validation_loss:.6f}',
                flush=True,
            )
        if epochs_without_improvement >= patience:
            print(
                f'[train] Early stopping after {epochs_trained} epochs; best validation loss={best_validation_loss:.6f} at epoch {best_epoch}.',
                flush=True,
            )
            break
    if best_state_dict is None:
        raise RuntimeError('GAT-træningen producerede ingen valideringsmodel.')
    model.load_state_dict(best_state_dict)
    metadata = {
        'schema_version': SCHEMA_VERSION,
        'model_selection': model_selection,
        'model_path': str(model_file.resolve()),
        'metadata_path': str(metadata_file.resolve()),
        'map_size': coordinate_scale,
        'artifact_provenance': artifact_provenance,
        'training_settings_fingerprint': fingerprint(gat_settings),
        'loss_function': 'BCEWithLogitsLoss',
        'loss_weighting': 'positive_term_only',
        'pos_weight': positive_weight,
        'loss_reduction': 'mean',
        'validation_loss_weighting': 'same_as_training',
        'label_support': 'hard_binary_or_soft_[0,1]',
        'loss_node_policy': 'all_nodes_including_source_and_sink',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'training_source': training_source,
        'k': k if training_source == 'k_best_grasp' else 1,
        'selected_instance_ids': selected_instance_ids,
        'training_example_count': len(examples),
        'training_instance_ids': sorted({example['instance_id'] for example in training_examples}),
        'validation_instance_ids': sorted(validation_ids),
        'training_example_count_after_split': len(training_examples),
        'validation_example_count': len(validation_examples),
        'feature_names': feature_names,
        'feature_settings': feature_settings,
        'edge_feature_names': EDGE_FEATURE_NAMES,
        'max_node_count': max_node_count,
        'num_layers': 2,
        'hidden_channels': gat_settings['hidden_channels'],
        'heads': gat_settings.get('heads', 4),
        'epochs': gat_settings['epochs'],
        'epochs_trained': epochs_trained,
        'best_epoch': best_epoch,
        'best_validation_loss': best_validation_loss,
        'validation_fraction': validation_fraction,
        'patience': patience,
        'min_delta': min_delta,
        'learning_rate': gat_settings['learning_rate'],
        'weight_decay': gat_settings['weight_decay'],
        'dropout': gat_settings['dropout'],
        'negative_slope': gat_settings['negative_slope'],
        'seed': gat_settings['seed'],
        'epoch_losses': epoch_losses,
        'validation_losses': validation_losses,
    }
    atomic_torch_save({'state_dict': model.state_dict(), 'metadata': metadata}, model_file)
    atomic_json(metadata_file, metadata)
    atomic_json(model_file.parent / 'active_model.json', {'selection': model_selection})
    return metadata

def _positive_weight(gat_settings: dict) -> float:
    """Validate before importing torch or starting any expensive work."""
    value = gat_settings.get('pos_weight', 2.0)
    return float(value)

def _make_loss_function(gat_settings: dict, *, device=None, dtype=None):
    """Weight only the positive term; use raw logits, not sigmoid probabilities."""
    value = _positive_weight(gat_settings)
    import torch
    return torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([value], dtype=dtype or torch.float32, device=device),
        reduction='mean',
    )

def _run_training_stage(settings, dataset_path, model_path, metadata_path):
    """Preserve the consolidated project's input selection and provenance flow."""
    _positive_weight(settings['gat'])
    from orienteering.core.config import configured_path, _grasp_settings
    from orienteering.solvers.methods import grasp_methods, label_method
    from orienteering.core.artifacts import validate_dataset_file
    from orienteering.model.graphs import _run_dataset_stage
    manifest = json.loads(configured_path(settings['paths']['scenario_manifest']).read_text(encoding='utf-8'))
    examples = _run_dataset_stage(settings, manifest, configured_path(settings['paths']['results']), dataset_path)
    sidecar = validate_dataset_file(settings, dataset_path)
    from orienteering.model.checkpoints import canonical_selection, selection_from_examples
    requested = settings['_public']['train'].get('checkpoint')
    if requested is not None and canonical_selection(requested) != selection_from_examples(examples):
        raise ValueError('Requested model parameters do not match the eligible training data. '
                         'Change training inputs or omit the model selector when training.')
    metadata = train_gat(
        examples,
        settings['gat'],
        settings['solver_selection']['training_source'],
        grasp_methods(settings, 'training')[label_method(settings)]['k'],
        sorted({example['instance_id'] for example in examples}),
        dataset_path,
        model_path,
        metadata_path,
        artifact_provenance=sidecar['provenance'],
    )
    if not settings.get('keep_training_dataset', True):
        Path(dataset_path).unlink()
    return metadata
