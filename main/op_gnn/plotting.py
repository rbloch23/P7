"""Tegn valgte løsninger gennem projektets eksisterende plotfunktion."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean

from main.setup.load_instance import Instance
from main.setup.plotting import plot_instance


def plot_solutions(
    instance_id: str,
    instance: Instance,
    results: dict,
    output_directory: str | Path,
) -> list[Path]:
    """Gem instans-, Exact-, GRASP- og GAT+Exact-figurer for én valgt situation."""
    # Hver scenariefigur får sin egen mappe, så billeder fra metoder ikke overskriver.
    destination = Path(output_directory) / instance_id
    destination.mkdir(parents=True, exist_ok=True)
    plot_paths = [
        plot_instance(
            instance,
            destination / "instance.png",
            title=f"Scenarie {instance_id}",
        )
    ]
    # De oprindelige plotfunktioner får alle ruter på samme fulde instans.
    for method, title in (
        ("exact", "Exact Solver"),
        ("grasp", "GRASP Solver"),
        ("gat_exact", "GAT + Exact Solver"),
    ):
        if method in results:
            plot_paths.append(
                plot_instance(
                    instance,
                    destination / f"{method}.png",
                    route=results[method]["route"],
                    title=title,
                    faded_nodes=set(results[method].get("removed_nodes", [])),
                )
            )
    return plot_paths


def plot_solution_score_runtime_boxplots(
    comparison: dict,
    output_path: str | Path,
) -> Path:
    """Plot score and runtime distributions for each comparison method."""
    method_values: dict[str, dict[str, list[float]]] = {}
    for instance in comparison.get("instances", []):
        for method, result in instance.get("methods", {}).items():
            method_values.setdefault(
                method,
                {"scores": [], "runtimes": []},
            )
            method_values[method]["scores"].append(result["objective_score"])
            method_values[method]["runtimes"].append(result["runtime"])
    if not method_values:
        raise ValueError("Comparison contains no method results to plot.")

    import matplotlib.pyplot as plt

    methods = sorted(method_values)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 8),
        sharex=True,
    )
    axes[0].boxplot(
        [method_values[method]["scores"] for method in methods],
        tick_labels=methods,
    )
    axes[0].set_ylabel("Solution score")
    axes[0].set_title("Solution score distribution by solve")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].boxplot(
        [method_values[method]["runtimes"] for method in methods],
        tick_labels=methods,
    )
    axes[1].set_xlabel("Solve method")
    axes[1].set_ylabel("Runtime (seconds)")
    axes[1].set_title("Runtime distribution by solve")
    axes[1].grid(True, axis="y", alpha=0.3)
    figure.suptitle("Solution scores and runtimes across testing instances")
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def _chord_distance_weights(
    thresholds: list[float],
    weighting: dict | None,
) -> list[float]:
    """Return configurable multipliers, favoring lower thresholds."""
    if not weighting or not weighting.get("enabled", True):
        return [1.0] * len(thresholds)
    if len(thresholds) < 2 or thresholds[0] == thresholds[-1]:
        return [1.0] * len(thresholds)

    function = weighting.get("function", "power")
    strength = weighting.get("strength", 1.0)
    exponent = weighting.get("exponent", 1.0)
    if (
        function not in {"linear", "power", "exponential"}
        or not isinstance(strength, (int, float))
        or isinstance(strength, bool)
        or not math.isfinite(strength)
        or strength < 0
        or not isinstance(exponent, (int, float))
        or isinstance(exponent, bool)
        or not math.isfinite(exponent)
        or exponent <= 0
    ):
        raise ValueError(
            "Invalid chord-distance weighting; use linear, power, or "
            "exponential with non-negative strength and positive exponent."
        )

    start = thresholds[0]
    span = thresholds[-1] - start
    weights = []
    for threshold in thresholds:
        lower_threshold_fraction = 1.0 - (threshold - start) / span
        if function == "linear":
            emphasis = lower_threshold_fraction
        elif function == "power":
            emphasis = lower_threshold_fraction ** exponent
        else:
            emphasis = (
                math.exp(exponent * lower_threshold_fraction) - 1.0
            ) / (math.exp(exponent) - 1.0)
        weights.append(1.0 + strength * emphasis)
    return weights


def plot_exact_route_retention_by_threshold(
    instances: list[dict],
    thresholds: list[float],
    output_path: str | Path,
    chord_distance_weighting: dict | None = None,
) -> Path:
    """Plot exact-route pruning at each GAT importance threshold."""
    if not instances:
        raise ValueError("At least one instance is required for the plot.")
    if not thresholds:
        raise ValueError("At least one importance threshold is required.")

    pruned_exact_counts_by_threshold = []
    pruned_non_exact_counts_by_threshold = []
    pruned_total_counts_by_threshold = []
    for threshold in thresholds:
        pruned_exact_counts = []
        pruned_non_exact_counts = []
        pruned_total_counts = []
        for instance in instances:
            exact_route = instance["exact"]["route"]
            exact_route_nodes = set(exact_route)
            importances = instance["gat_exact"]["node_importance"]
            source = instance["source"]
            sink = instance["sink"]
            total_node_count = len(importances)
            pruned_exact_counts.append(
                100.0
                * sum(
                    node not in {source, sink}
                    and
                    importances.get(str(node), importances.get(node, -1.0))
                    < threshold
                    for node in exact_route
                )
                / total_node_count
            )
            pruned_non_exact_counts.append(
                100.0
                * sum(
                    node_id not in exact_route_nodes and importance < threshold
                    for raw_node, importance in importances.items()
                    for node_id in [int(raw_node)]
                )
                / total_node_count
            )
            pruned_total_counts.append(
                100.0
                * sum(
                    node_id not in {source, sink} and importance < threshold
                    for raw_node, importance in importances.items()
                    for node_id in [int(raw_node)]
                )
                / total_node_count
            )
        pruned_exact_counts_by_threshold.append(pruned_exact_counts)
        pruned_non_exact_counts_by_threshold.append(pruned_non_exact_counts)
        pruned_total_counts_by_threshold.append(pruned_total_counts)

    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    multiple_instances = len(instances) > 1
    if multiple_instances:
        pruned_exact_values = [
            mean(counts) for counts in pruned_exact_counts_by_threshold
        ]
        pruned_non_exact_values = [
            mean(counts) for counts in pruned_non_exact_counts_by_threshold
        ]
    else:
        pruned_exact_values = [
            counts[0] for counts in pruned_exact_counts_by_threshold
        ]
        pruned_non_exact_values = [
            counts[0] for counts in pruned_non_exact_counts_by_threshold
        ]
    pruned_total_values = (
        [
            mean(counts)
            for counts in pruned_total_counts_by_threshold
        ]
        if multiple_instances
        else [
            counts[0] for counts in pruned_total_counts_by_threshold
        ]
    )
    axes.plot(
        thresholds,
        pruned_exact_values,
        marker="o",
        label=(
            "Mean exact-route nodes pruned"
            if multiple_instances
            else "Exact-route nodes pruned"
        ),
    )
    axes.plot(
        thresholds,
        pruned_non_exact_values,
        marker="s",
        label=(
            "Mean non-exact nodes pruned"
            if multiple_instances
            else "Non-exact nodes pruned"
        ),
    )
    axes.plot(
        thresholds,
        pruned_total_values,
        marker="^",
        label="Mean total nodes pruned" if multiple_instances else "Total nodes pruned",
    )
    elbow_index = None
    if len(thresholds) >= 3 and thresholds[0] != thresholds[-1]:
        x_start = thresholds[0]
        x_span = thresholds[-1] - x_start
        y_start = pruned_total_values[0]
        y_span = pruned_total_values[-1] - y_start
        chord_length = math.hypot(1.0, 1.0)
        distances = []
        for index, (threshold, value) in enumerate(
            zip(thresholds, pruned_total_values)
        ):
            normalized_x = (threshold - x_start) / x_span
            normalized_y = (
                0.0
                if y_span == 0
                else (value - y_start) / y_span
            )
            chord_y = normalized_x
            distances.append(
                abs(normalized_y - chord_y) / chord_length
            )
        weights = _chord_distance_weights(thresholds, chord_distance_weighting)
        distances = [
            distance * weight
            for distance, weight in zip(distances, weights)
        ]
        interior_indices = range(1, len(thresholds) - 1)
        elbow_index = max(interior_indices, key=distances.__getitem__)
        axes.plot(
            [thresholds[0], thresholds[-1]],
            [pruned_total_values[0], pruned_total_values[-1]],
            linestyle=":",
            color="tab:gray",
            label="Total-pruning chord",
        )
        axes.scatter(
            [thresholds[elbow_index]],
            [pruned_total_values[elbow_index]],
            color="tab:red",
            zorder=5,
            label=(
                "Elbow (max distance to chord): "
                f"{thresholds[elbow_index]:.3g}"
            ),
        )
    if multiple_instances:
        axes.fill_between(
            thresholds,
            [
                min(counts)
                for counts in pruned_exact_counts_by_threshold
            ],
            [
                max(counts)
                for counts in pruned_exact_counts_by_threshold
            ],
            alpha=0.2,
            label="Exact-route pruning range",
        )
    axes.set_xlabel("Importance threshold")
    axes.set_ylabel("Nodes pruned (% of total instance nodes)")
    instance_label = (
        "testing instances"
        if multiple_instances
        else f"testing instance {instances[0]['instance_id']}"
    )
    axes.set_title(f"Exact-solution node pruning for {instance_label}")
    threshold_min = min(thresholds)
    threshold_max = max(thresholds)
    threshold_padding = (
        0.05 if threshold_min == threshold_max
        else 0.05 * (threshold_max - threshold_min)
    )
    axes.set_xlim(
        threshold_min - threshold_padding,
        threshold_max + threshold_padding,
    )
    axes.set_xticks(thresholds)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_importance_score_distribution(
    instances: list[dict],
    thresholds: list[float],
    output_path: str | Path,
) -> Path:
    """Plot the distribution of predicted node-importance scores."""
    if not instances:
        raise ValueError("At least one instance is required for the plot.")
    if not thresholds:
        raise ValueError("At least one importance threshold is required.")

    scores = [
        importance
        for instance in instances
        for importance in instance["node_importance"].values()
    ]
    if not scores:
        raise ValueError("The instances contain no node-importance scores.")

    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 5))
    axes.hist(
        scores,
        bins=20,
        range=(0.0, 1.0),
        weights=[100.0 / len(scores)] * len(scores),
        edgecolor="white",
    )
    for threshold in thresholds:
        axes.axvline(
            threshold,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )
    axes.set_xlabel("Predicted node importance score")
    axes.set_ylabel("Nodes (% of all testing nodes)")
    axes.set_title("Distribution of node-importance scores across testing instances")
    axes.set_xlim(0.0, 1.0)
    axes.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_node_importance_by_threshold(
    instance: dict,
    thresholds: list[float],
    output_path: str | Path,
    chord_distance_weighting: dict | None = None,
    pruning_threshold: float | None = None,
) -> Path:
    """Plot node IDs ordered by importance against the threshold axis."""
    if not thresholds:
        raise ValueError("At least one importance threshold is required.")

    importance_items = [
        (int(node), importance)
        for node, importance in instance["node_importance"].items()
    ]
    if not importance_items:
        raise ValueError("The instance contains no node-importance scores.")
    importance_items.sort(key=lambda item: (item[1], item[0]))
    node_ids = [node for node, _ in importance_items]
    scores = [score for _, score in importance_items]
    exact_route_nodes = set(instance.get("exact_route", []))
    pruned_percentages = [
        100.0 * sum(score < threshold for score in scores) / len(scores)
        for threshold in thresholds
    ]
    distances = [math.nan] * len(thresholds)
    elbow_index = None
    if len(thresholds) >= 3 and thresholds[0] != thresholds[-1]:
        x_start = thresholds[0]
        x_span = thresholds[-1] - x_start
        y_start = pruned_percentages[0]
        y_span = pruned_percentages[-1] - y_start
        for index, (threshold, percentage) in enumerate(
            zip(thresholds, pruned_percentages)
        ):
            normalized_x = (threshold - x_start) / x_span
            normalized_y = (
                0.0
                if y_span == 0
                else (percentage - y_start) / y_span
            )
            distances[index] = abs(normalized_y - normalized_x) / math.sqrt(2.0)
        weights = _chord_distance_weights(thresholds, chord_distance_weighting)
        distances = [
            distance * weight
            for distance, weight in zip(distances, weights)
        ]
        interior_indices = range(1, len(thresholds) - 1)
        elbow_index = max(interior_indices, key=distances.__getitem__)

    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure_height = max(5.0, min(14.0, 3.0 + 0.12 * len(node_ids)))
    figure, (axes, distance_axes) = plt.subplots(
        2,
        1,
        figsize=(8, figure_height + 2.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    for position, (node_id, score) in enumerate(zip(node_ids, scores)):
        node_color = (
            "tab:orange" if node_id in exact_route_nodes else "tab:blue"
        )
        axes.plot(
            [thresholds[0], score],
            [position, position],
            color=node_color,
            linewidth=1.0,
        )
    axes.scatter(
        scores,
        range(len(node_ids)),
        color=[
            "tab:orange" if node_id in exact_route_nodes else "tab:blue"
            for node_id in node_ids
        ],
        s=18,
    )
    if exact_route_nodes:
        axes.plot(
            [],
            [],
            color="tab:orange",
            label="Node in exact solution",
        )
        axes.plot(
            [],
            [],
            color="tab:blue",
            label="Node not in exact solution",
        )
    for threshold in thresholds:
        axes.axvline(
            threshold,
            color="tab:gray",
            linestyle="--",
            linewidth=0.7,
            alpha=0.5,
        )
    axes.set_ylabel("Node ID (ordered by increasing importance)")
    axes.set_yticks(range(len(node_ids)))
    axes.set_yticklabels(node_ids)
    axes.set_xticks(thresholds)
    threshold_min = min(thresholds)
    threshold_max = max(max(thresholds), max(scores))
    threshold_padding = (
        0.05 if threshold_min == threshold_max
        else 0.05 * (threshold_max - threshold_min)
    )
    axes.set_xlim(
        threshold_min - threshold_padding,
        threshold_max + threshold_padding,
    )
    axes.set_title(
        "Node importance scores by threshold for "
        f"testing instance {instance['instance_id']}"
    )
    axes.grid(True, axis="y", alpha=0.2)
    axes.legend(loc="upper left")
    distance_axes.plot(
        thresholds,
        distances,
        color="tab:red",
        marker="d",
        linestyle="--",
        label="Distance to pruning chord",
    )
    if elbow_index is not None:
        distance_axes.scatter(
            [thresholds[elbow_index]],
            [distances[elbow_index]],
            color="tab:red",
            zorder=5,
            label=f"Elbow: {thresholds[elbow_index]:.3g}",
        )
    if pruning_threshold is not None:
        axes.axvline(
            pruning_threshold,
            color="tab:green",
            linewidth=1.5,
            label=f"Pruning threshold: {pruning_threshold:.3g}",
        )
        nearest_index = min(
            range(len(thresholds)),
            key=lambda index: abs(thresholds[index] - pruning_threshold),
        )
        distance_axes.scatter(
            [pruning_threshold],
            [distances[nearest_index]],
            color="tab:green",
            marker="x",
            s=55,
            zorder=6,
            label=f"Pruning threshold: {pruning_threshold:.3g}",
        )
    distance_axes.set_xlabel("Importance threshold")
    distance_axes.set_ylabel("Distance to chord")
    distance_axes.set_xticks(thresholds)
    distance_axes.grid(True, axis="y", alpha=0.2)
    distance_axes.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_average_node_importance_by_threshold(
    instances: list[dict],
    thresholds: list[float],
    output_path: str | Path,
    chord_distance_weighting: dict | None = None,
) -> Path:
    """Plot mean pruning and chord distance across all instances."""
    if not instances:
        raise ValueError("At least one instance is required for the plot.")
    pruning_percentages = [
        sum(
            100.0
            * sum(
                importance < threshold
                for importance in instance["node_importance"].values()
            )
            / len(instance["node_importance"])
            for instance in instances
        )
        / len(instances)
        for threshold in thresholds
    ]
    x_start, x_end = thresholds[0], thresholds[-1]
    x_span = x_end - x_start
    y_span = pruning_percentages[-1] - pruning_percentages[0]
    distances = [
        abs(
            (
                0.0
                if y_span == 0
                else (value - pruning_percentages[0]) / y_span
            )
            - (threshold - x_start) / x_span
        )
        / math.sqrt(2.0)
        for threshold, value in zip(thresholds, pruning_percentages)
    ] if x_span else [math.nan] * len(thresholds)
    weights = _chord_distance_weights(thresholds, chord_distance_weighting)
    distances = [distance * weight for distance, weight in zip(distances, weights)]
    elbow_index = (
        max(range(1, len(thresholds) - 1), key=distances.__getitem__)
        if len(thresholds) >= 3 and x_span
        else None
    )

    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, (axes, distance_axes) = plt.subplots(
        2, 1, figsize=(8, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    axes.plot(thresholds, pruning_percentages, marker="o", label="Mean nodes pruned")
    distance_axes.plot(
        thresholds,
        distances,
        color="tab:red",
        marker="d",
        linestyle="--",
        label="Mean distance to pruning chord",
    )
    if elbow_index is not None:
        for target_axes, values in (
            (axes, pruning_percentages),
            (distance_axes, distances),
        ):
            target_axes.scatter(
                [thresholds[elbow_index]],
                [values[elbow_index]],
                color="tab:red",
                zorder=5,
                label=f"Elbow: {thresholds[elbow_index]:.3g}",
            )
    axes.set_ylabel("Mean nodes pruned (%)")
    axes.set_title("Mean node pruning and distance to chord across instances")
    distance_axes.set_xlabel("Importance threshold")
    distance_axes.set_ylabel("Distance to chord")
    axes.set_xticks(thresholds)
    axes.grid(True, alpha=0.25)
    distance_axes.grid(True, alpha=0.25)
    axes.legend(loc="upper left")
    distance_axes.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
