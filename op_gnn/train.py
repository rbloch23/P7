"""Train and evaluate the Orienteering GAT."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from op_gnn.config import TrainConfig
from op_gnn.data import LabelSource, OrienteeringDataset, load_labeled_instances
from op_gnn.metrics import classification_metrics
from op_gnn.model import OrienteeringGAT


def _split_indices(count: int, config: TrainConfig) -> tuple[list[int], list[int], list[int]]:
    if count < 3:
        raise ValueError("At least three labeled instances are required for graph splits")
    indices = list(range(count))
    random.Random(config.seed).shuffle(indices)
    train_count = max(1, int(count * config.train_fraction))
    validation_count = max(1, int(count * config.validation_fraction))
    if train_count + validation_count >= count:
        train_count = count - 2
        validation_count = 1
    return (
        indices[:train_count],
        indices[train_count : train_count + validation_count],
        indices[train_count + validation_count :],
    )


def _training_labels(dataset: OrienteeringDataset, index: int) -> torch.Tensor:
    labels = dataset[index].y
    if not isinstance(labels, torch.Tensor):
        raise ValueError(f"Training graph {index} does not contain node labels")
    return labels


def _evaluate(
    model: OrienteeringGAT,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float,
) -> tuple[float, dict[str, float | None]]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    loss_total = 0.0
    node_total = 0
    with torch.no_grad():
        for graph in loader:
            graph = graph.to(device)
            logits = model(graph)
            loss = loss_fn(logits, graph.y)
            loss_total += float(loss) * graph.y.numel()
            node_total += graph.y.numel()
            labels.append(graph.y.cpu().numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return (
        loss_total / node_total,
        classification_metrics(
            np.concatenate(labels), np.concatenate(probabilities), threshold
        ),
    )


def train_model(
    manifest_path: str | Path,
    config: TrainConfig | None = None,
    checkpoint_path: str | Path = "checkpoints/orienteering_gat.pt",
    label_source: LabelSource = "prefer_exact",
    allow_grasp_fallback: bool = True,
    device_name: str | None = None,
) -> dict[str, object]:
    """Train with graph-level splits and save the best validation checkpoint."""
    settings = config or TrainConfig()
    examples = load_labeled_instances(
        manifest_path,
        label_source=label_source,
        allow_grasp_fallback=allow_grasp_fallback,
    )
    dataset = OrienteeringDataset(examples)
    train_indices, validation_indices, test_indices = _split_indices(len(dataset), settings)

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_loader = DataLoader(
        [dataset[index] for index in train_indices],
        batch_size=settings.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(settings.seed),
    )
    validation_loader = DataLoader(
        [dataset[index] for index in validation_indices],
        batch_size=settings.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        [dataset[index] for index in test_indices],
        batch_size=settings.batch_size,
        shuffle=False,
    )

    positive_count = sum(
        int(_training_labels(dataset, index).sum().item()) for index in train_indices
    )
    total_count = sum(
        _training_labels(dataset, index).numel() for index in train_indices
    )
    if positive_count == 0:
        raise ValueError("Training labels contain no selected nodes")
    negative_count = total_count - positive_count
    positive_weight = torch.tensor(
        [negative_count / positive_count if negative_count else 1.0],
        dtype=torch.float,
        device=device,
    )

    model = OrienteeringGAT(settings.model).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, settings.epochs + 1):
        model.train()
        for graph in train_loader:
            graph = graph.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(graph), graph.y)
            loss.backward()
            optimizer.step()

        validation_loss, _ = _evaluate(
            model, validation_loader, loss_fn, device, settings.probability_threshold
        )
        history.append({"epoch": float(epoch), "validation_loss": validation_loss})
        if validation_loss < best_loss - settings.min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= settings.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint")
    model.load_state_dict(best_state)
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = checkpoint.with_name(checkpoint.name + ".tmp")
    torch.save(
        {
            "model_state_dict": best_state,
            "model_config": model.config_dict(),
            "probability_threshold": settings.probability_threshold,
            "seed": settings.seed,
        },
        temporary_checkpoint,
    )
    os.replace(temporary_checkpoint, checkpoint)

    test_loss, test_metrics = _evaluate(
        model, test_loader, loss_fn, device, settings.probability_threshold
    )
    return {
        "checkpoint": str(checkpoint),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "split_sizes": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "history": history,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON labeled-instance manifest")
    parser.add_argument("--config", default="settings/experiment.json")
    parser.add_argument("--checkpoint", default="checkpoints/orienteering_gat.pt")
    parser.add_argument(
        "--label-source",
        choices=("prefer_exact", "exact", "grasp"),
        default="prefer_exact",
    )
    parser.add_argument(
        "--no-grasp-fallback",
        action="store_true",
        help="With prefer_exact labels, fail instead of falling back to GRASP",
    )
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda")
    args = parser.parse_args(argv)
    result = train_model(
        args.manifest,
        TrainConfig.from_json(args.config),
        args.checkpoint,
        args.label_source,
        allow_grasp_fallback=not args.no_grasp_fallback,
        device_name=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
