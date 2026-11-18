"""Træn, gem og dokumentér GAT-modellen ud fra solver-genererede grafer."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from main.op_gnn.dataset_creation import EDGE_FEATURE_NAMES, FEATURE_NAMES
from main.op_gnn.gat_model import GraphAttentionNetwork


def _example_tensors(example: dict) -> tuple[torch.Tensor, ...]:
    """Konvertér ét grafeksempel til tensors, der kan bruges af modellen."""
    features = torch.tensor(example["features"], dtype=torch.float32)
    edge_index = torch.tensor(
        example["edges"],
        dtype=torch.long,
    ).t().contiguous()
    edge_features = torch.tensor(example["edge_features"], dtype=torch.float32)
    labels = torch.tensor(example["labels"], dtype=torch.float32)
    return features, edge_index, edge_features, labels


def _validation_loss(
    model: GraphAttentionNetwork,
    examples: list[dict],
    loss_function: nn.Module,
) -> float:
    """Beregn gennemsnitligt validationstab uden gradientberegning."""
    losses = []
    model.eval()
    with torch.no_grad():
        for example in examples:
            features, edge_index, edge_features, labels = _example_tensors(example)
            losses.append(
                loss_function(
                    model(features, edge_index, edge_features),
                    labels,
                ).item()
            )
    return sum(losses) / len(losses)


def train_gat(
    examples: list[dict],
    gat_settings: dict,
    training_source: str,
    k: int,
    selected_instance_ids: list[str],
    dataset_path: str | Path,
    model_path: str | Path,
    metadata_path: str | Path,
) -> dict:
    """Optimer binær nodeklassifikation og gem vægte, datasæt og træningsmetadata."""
    if not examples:
        raise ValueError("GAT-træning kræver mindst ét grafeksempel.")
    patience = gat_settings.get("patience", 20)
    min_delta = gat_settings.get("min_delta", 0.0001)
    validation_fraction = gat_settings.get("validation_fraction", 0.2)
    if patience < 1:
        raise ValueError("GAT patience skal være mindst 1.")
    if min_delta < 0:
        raise ValueError("GAT min_delta skal være ikke-negativ.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction skal være større end 0 og mindre end 1.")

    instance_ids = sorted({example["instance_id"] for example in examples})
    if len(instance_ids) < 2:
        raise ValueError(
            "GAT-træning med early stopping kræver mindst to forskellige "
            "træningsinstanser, så der kan oprettes en separat valideringsmængde."
        )
    random.Random(gat_settings["seed"]).shuffle(instance_ids)
    validation_count = max(1, round(len(instance_ids) * validation_fraction))
    validation_count = min(validation_count, len(instance_ids) - 1)
    validation_ids = set(instance_ids[:validation_count])
    training_examples = [
        example for example in examples
        if example["instance_id"] not in validation_ids
    ]
    validation_examples = [
        example for example in examples
        if example["instance_id"] in validation_ids
    ]

    # Gem alle artefakter i de konfigurerede mapper og bevar datasættet til reproduktion.
    dataset_file = Path(dataset_path)
    model_file = Path(model_path)
    metadata_file = Path(metadata_path)
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_file.write_text(json.dumps(examples, indent=2), encoding="utf-8")

    # Samme seed giver reproducerbar initialisering og træningsrækkefølge.
    torch.manual_seed(gat_settings["seed"])
    max_node_count = max(
        (example.get("max_node_count", 100) for example in examples),
        default=100,
    )
    model = GraphAttentionNetwork(
        input_channels=len(FEATURE_NAMES),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=gat_settings["hidden_channels"],
        heads=gat_settings.get("heads", 4),
        dropout=gat_settings["dropout"],
        negative_slope=gat_settings["negative_slope"],
        max_node_count=max_node_count,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=gat_settings["learning_rate"],
        weight_decay=gat_settings["weight_decay"],
    )
    loss_function = nn.BCEWithLogitsLoss()
    epoch_losses = []
    validation_losses = []
    epochs = gat_settings["epochs"]
    progress_interval = max(1, epochs // 10)
    best_validation_loss = float("inf")
    best_state_dict = None
    epochs_without_improvement = 0
    epochs_trained = 0

    # Hold alle løsninger fra samme instans i samme split for at undgå datalækage.
    for epoch in range(epochs):
        example_losses = []
        model.train()
        for example in training_examples:
            features, edge_index, edge_features, labels = _example_tensors(example)
            optimizer.zero_grad()
            logits = model(features, edge_index, edge_features)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            example_losses.append(loss.item())
        epoch_losses.append(sum(example_losses) / len(example_losses))
        validation_loss = _validation_loss(
            model,
            validation_examples,
            loss_function,
        )
        validation_losses.append(validation_loss)
        epochs_trained = epoch + 1
        if validation_loss < best_validation_loss - min_delta:
            best_validation_loss = validation_loss
            best_state_dict = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if (
            epochs_trained % progress_interval == 0
            or epochs_trained == epochs
            or epochs_without_improvement >= patience
        ):
            print(
                f"[train] Epoch {epochs_trained}/{epochs}, "
                f"loss={epoch_losses[-1]:.6f}, "
                f"val_loss={validation_loss:.6f}",
                flush=True,
            )
        if epochs_without_improvement >= patience:
            print(
                f"[train] Early stopping after {epochs_trained} epochs; "
                f"best validation loss={best_validation_loss:.6f} "
                f"at epoch {best_epoch}.",
                flush=True,
            )
            break

    if best_state_dict is None:
        raise RuntimeError("GAT-træningen producerede ingen valideringsmodel.")
    model.load_state_dict(best_state_dict)

    # Metadata beskriver mål, udvalg, arkitektur og læringsforløb sammen med vægtene.
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_source": training_source,
        "k": k if training_source == "k_best_grasp" else 1,
        "selected_instance_ids": selected_instance_ids,
        "training_example_count": len(examples),
        "training_instance_ids": sorted(
            {example["instance_id"] for example in training_examples}
        ),
        "validation_instance_ids": sorted(validation_ids),
        "training_example_count_after_split": len(training_examples),
        "validation_example_count": len(validation_examples),
        "feature_names": FEATURE_NAMES,
        "edge_feature_names": EDGE_FEATURE_NAMES,
        "max_node_count": max_node_count,
        "num_layers": 2,
        "hidden_channels": gat_settings["hidden_channels"],
        "heads": gat_settings.get("heads", 4),
        "epochs": gat_settings["epochs"],
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "validation_fraction": validation_fraction,
        "patience": patience,
        "min_delta": min_delta,
        "learning_rate": gat_settings["learning_rate"],
        "weight_decay": gat_settings["weight_decay"],
        "dropout": gat_settings["dropout"],
        "negative_slope": gat_settings["negative_slope"],
        "seed": gat_settings["seed"],
        "epoch_losses": epoch_losses,
        "validation_losses": validation_losses,
    }
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, model_file)
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
