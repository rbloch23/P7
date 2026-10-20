"""Træn, gem og dokumentér GAT-modellen ud fra solver-genererede grafer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from main.op_gnn.dataset_creation import EDGE_FEATURE_NAMES, FEATURE_NAMES
from main.op_gnn.gat_model import GraphAttentionNetwork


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
    model = GraphAttentionNetwork(
        input_channels=len(FEATURE_NAMES),
        edge_channels=len(EDGE_FEATURE_NAMES),
        hidden_channels=gat_settings["hidden_channels"],
        heads=gat_settings.get("heads", 4),
        dropout=gat_settings["dropout"],
        negative_slope=gat_settings["negative_slope"],
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=gat_settings["learning_rate"],
        weight_decay=gat_settings["weight_decay"],
    )
    loss_function = nn.BCEWithLogitsLoss()
    epoch_losses = []
    epochs = gat_settings["epochs"]
    progress_interval = max(1, epochs // 10)

    # Hvert grafeksempel trænes separat, så varierende grafstørrelser understøttes.
    for epoch in range(epochs):
        example_losses = []
        for example in examples:
            features = torch.tensor(example["features"], dtype=torch.float32)
            edge_index = torch.tensor(example["edges"], dtype=torch.long).t().contiguous()
            edge_features = torch.tensor(
                example["edge_features"],
                dtype=torch.float32,
            )
            labels = torch.tensor(example["labels"], dtype=torch.float32)
            optimizer.zero_grad()
            logits = model(features, edge_index, edge_features)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            example_losses.append(loss.item())
        epoch_losses.append(sum(example_losses) / len(example_losses))
        if (
            (epoch + 1) % progress_interval == 0
            or epoch + 1 == epochs
        ):
            print(
                f"[train] Epoch {epoch + 1}/{epochs}, "
                f"loss={epoch_losses[-1]:.6f}",
                flush=True,
            )

    # Metadata beskriver mål, udvalg, arkitektur og læringsforløb sammen med vægtene.
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_source": training_source,
        "k": k if training_source == "k_best_grasp" else 1,
        "selected_instance_ids": selected_instance_ids,
        "training_example_count": len(examples),
        "feature_names": FEATURE_NAMES,
        "edge_feature_names": EDGE_FEATURE_NAMES,
        "num_layers": 2,
        "hidden_channels": gat_settings["hidden_channels"],
        "heads": gat_settings.get("heads", 4),
        "epochs": gat_settings["epochs"],
        "learning_rate": gat_settings["learning_rate"],
        "weight_decay": gat_settings["weight_decay"],
        "dropout": gat_settings["dropout"],
        "negative_slope": gat_settings["negative_slope"],
        "seed": gat_settings["seed"],
        "epoch_losses": epoch_losses,
    }
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, model_file)
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
