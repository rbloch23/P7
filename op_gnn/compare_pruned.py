"""Compare selected GNN pruning models against the existing test instances."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Sequence, TypedDict

from grasp_solver import grasp_orienteering
from op_gnn.predict import OrienteeringPredictor
from op_gnn.pruning import prune_instance
from op_gnn.run_experiment import (
    _experiment_directory,
    category_name,
    select_categories,
)
from problem import load_instance
from plotting import plot_all_solutions

if TYPE_CHECKING:
    from exact_solver import ExactResult
    from problem import Instance

ROOT = Path(__file__).resolve().parents[1]
ResultColumn = Literal[
    "node_count",
    "tmax",
    "model_selector",
    "instance",
    "method",
    "objective",
    "runtime_seconds",
    "solver_runtime_seconds",
    "gnn_pruning_runtime_seconds",
    "gap_percent",
    "gap_reference",
    "reference_exact_optimal",
    "retained_nodes",
]


class ComparisonRow(TypedDict):
    node_count: int
    tmax: float | None
    model_selector: str
    instance: str
    method: str
    objective: float
    runtime_seconds: float
    solver_runtime_seconds: float
    gnn_pruning_runtime_seconds: float
    gap_percent: float | None
    gap_reference: str
    reference_exact_optimal: bool | None
    retained_nodes: int


RESULT_COLUMNS: tuple[ResultColumn, ...] = (
    "node_count",
    "tmax",
    "model_selector",
    "instance",
    "method",
    "objective",
    "runtime_seconds",
    "solver_runtime_seconds",
    "gnn_pruning_runtime_seconds",
    "gap_percent",
    "gap_reference",
    "reference_exact_optimal",
    "retained_nodes",
)


def _solve_exact(instance: Instance) -> ExactResult:
    from exact_solver import solve_exact

    return solve_exact(instance)


def _cached_solution(
    record: dict[str, Any], key: str, value_key: str
) -> dict[str, Any] | None:
    """Read a previously solved route from a test manifest, if present."""
    if key not in record:
        return None
    solution = record[key]
    if (
        not isinstance(solution, dict)
        or not isinstance(solution.get("route"), list)
        or not solution["route"]
        or not isinstance(solution.get(value_key), (int, float))
    ):
        raise ValueError(f"Invalid {key} in test manifest record")
    runtime = solution.get("runtime_seconds")
    if (
        not isinstance(runtime, (int, float))
        or isinstance(runtime, bool)
        or not math.isfinite(runtime)
        or runtime < 0
    ):
        return None
    if key == "exact_solution" and not isinstance(solution.get("optimal"), bool):
        raise ValueError(f"Invalid {key} optimality status in test manifest record")
    return solution


def _gap_percent(reference: float, objective: float) -> float | None:
    if reference == 0:
        return 0.0 if objective == 0 else None
    return 100 * (reference - objective) / reference


def _write_csv(path: Path, rows: list[ComparisonRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row[column] for column in RESULT_COLUMNS} for row in rows
        )
    os.replace(temporary, path)


def _test_manifests(
    data_dir: Path, test_instance_mode: str = "published"
) -> list[tuple[int, Path]]:
    testing_root = data_dir / "instances" / "testing"
    if test_instance_mode == "published":
        directories = sorted(testing_root.glob("nodes_*"))
    elif test_instance_mode == "generated":
        directories = sorted(testing_root.glob("tmax_*/nodes_*"))
    else:
        raise ValueError(
            "generation.test_instance_mode must be 'published' or 'generated'"
        )
    return [
        (
            int(directory.name.removeprefix("nodes_")),
            directory / "testing_manifest.json",
        )
        for directory in directories
        if (directory / "testing_manifest.json").exists()
    ]


def compare_pruned_solutions(
    settings_path: str | Path = "settings/experiment.json",
    device: str = "cpu",
    selector: str | None = None,
    *,
    model_selector: str | None = None,
    test_sizes: Sequence[int] | None = None,
    test_selector: str | None = None,
    generate_plots: bool | None = None,
) -> list[ComparisonRow]:
    """Compare a selected model against independently selected test sizes.

    ``selector`` is retained as a compatibility shortcut: it selects both a
    model and its matching node-count test set. Prefer ``model_selector`` and
    ``test_sizes`` to select those independently.
    """
    if selector is not None and (
        model_selector is not None
        or test_sizes is not None
        or test_selector is not None
    ):
        raise ValueError(
            "Use either the legacy selector or model_selector/test_selector/test_sizes"
        )
    if test_selector is not None and test_sizes is not None:
        raise ValueError("Use either test_selector or test_sizes, not both")
    settings_file = Path(settings_path)
    if not settings_file.is_absolute():
        settings_file = ROOT / settings_file
    settings: dict[str, Any] = json.loads(settings_file.read_text(encoding="utf-8"))
    generation = settings["generation"]
    comparison = settings["comparison"]
    experiment_dir = _experiment_directory(generation)
    if selector is not None:
        selected_model = selector
        selected_test_sizes = None
        selected_test_selector = None
        if selector != "all":
            selected_test_selector = selector
    else:
        selected_model = model_selector or "all"
        selected_test_sizes = test_sizes
        selected_test_selector = test_selector

    if selected_model == "all":
        model_name = "all"
        model_tmax: float | None = None
        model_path = (
            experiment_dir
            / "instances"
            / "training"
            / "model"
            / "all_sizes"
            / "orienteering_gat.pt"
        )
    else:
        model_category = select_categories(generation, selected_model)[0]
        model_name = category_name(
            model_category["node_count"], model_category["tmax"]
        )
        model_tmax = model_category["tmax"]
        model_path = (
            experiment_dir
            / "instances"
            / "training"
            / model_name
            / "model"
            / "orienteering_gat.pt"
        )

    test_instance_mode = generation.get("test_instance_mode", "published")
    available_manifests = _test_manifests(experiment_dir, test_instance_mode)
    if selected_test_selector is not None:
        test_category = select_categories(generation, selected_test_selector)[0]
        if test_instance_mode == "generated":
            expected_test_manifest = (
                experiment_dir
                / "instances"
                / "testing"
                / f"tmax_{test_category['tmax']:g}"
                / f"nodes_{test_category['node_count']}"
                / "testing_manifest.json"
            )
            test_manifests = [
                (size, manifest)
                for size, manifest in available_manifests
                if manifest == expected_test_manifest
            ]
        else:
            test_manifests = [
                (size, manifest)
                for size, manifest in available_manifests
                if size == test_category["node_count"]
            ]
        if not test_manifests:
            raise FileNotFoundError(
                f"No indexed test instances for {selected_test_selector}; "
                "run op_gnn.run_experiment --action generate first."
            )
    elif selected_test_sizes is None:
        test_manifests = available_manifests
    else:
        if not selected_test_sizes or any(size < 2 for size in selected_test_sizes):
            raise ValueError("test_sizes must contain one or more node counts >= 2")
        sizes_available = {size for size, _ in available_manifests}
        missing_sizes = sorted(set(selected_test_sizes) - sizes_available)
        if missing_sizes:
            raise FileNotFoundError(
                f"No indexed test instances for node count(s) {missing_sizes}; "
                "run op_gnn.run_experiment --action generate or choose available sizes."
            )
        test_manifests = [
            (size, manifest)
            for size in dict.fromkeys(selected_test_sizes)
            for available_size, manifest in available_manifests
            if size == available_size
        ]
    model_categories = [(model_name, model_tmax, model_path, test_manifests)]

    top_k_percent = float(comparison["top_k_percent"])
    grasp_iterations = int(comparison["grasp_iterations"])
    use_exact = bool(comparison.get("use_exact", True))
    should_generate_plots = (
        bool(comparison.get("generate_plots", False))
        if generate_plots is None
        else generate_plots
    )
    seed = int(generation["seed"])
    rows: list[ComparisonRow] = []

    for selected_index, (name, tmax, checkpoint, manifests) in enumerate(
        model_categories
    ):
        if not manifests:
            raise FileNotFoundError(
                "No indexed test instances were found. Run "
                "op_gnn.run_experiment --action generate first."
            )
        predictor = OrienteeringPredictor(checkpoint, device_name=device)
        for node_count, manifest_path in manifests:
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Test manifest not found: {manifest_path}; run the generation "
                    "step to index existing test instances."
                )
            test_dir = manifest_path.parent
            records = json.loads(manifest_path.read_text(encoding="utf-8"))["instances"]
            if not records:
                raise ValueError(
                    f"No downloaded test instances with {node_count} nodes are "
                    f"available for the selected test size {node_count}"
                )
            for index, record in enumerate(records):
                instance_path = test_dir / record["instance"]
                instance = load_instance(instance_path)
                instance_name = str(Path(record["instance"]))
                grasp_solution = _cached_solution(
                    record, "grasp_solution", "score"
                )
                if grasp_solution is None:
                    started = time.perf_counter()
                    full_grasp_route, full_grasp_score = grasp_orienteering(
                        instance,
                        iterations=grasp_iterations,
                        seed=seed + selected_index * 1_000_000 + index,
                    )
                    full_grasp_runtime = time.perf_counter() - started
                else:
                    full_grasp_route = grasp_solution["route"]
                    full_grasp_score = float(grasp_solution["score"])
                    full_grasp_runtime = float(grasp_solution["runtime_seconds"])

                full_exact: ExactResult | None = None
                reduced_exact: ExactResult | None = None
                full_exact_runtime = 0.0
                if use_exact:
                    exact_solution = _cached_solution(
                        record, "exact_solution", "objective"
                    )
                    if exact_solution is None:
                        started = time.perf_counter()
                        full_exact = _solve_exact(instance)
                        full_exact_runtime = time.perf_counter() - started
                    else:
                        full_exact = exact_solution
                        full_exact_runtime = float(
                            exact_solution["runtime_seconds"]
                        )
                    reference_score = full_exact["objective"]
                    exact_optimal: bool | None = full_exact["optimal"]
                    gap_reference = "exact_optimum" if exact_optimal else "none"
                else:
                    reference_score = full_grasp_score
                    exact_optimal = None
                    gap_reference = "full_grasp"

                started = time.perf_counter()
                prediction = predictor.predict(instance)
                reduced = prune_instance(
                    instance,
                    prediction.probabilities,
                    top_k_percent=top_k_percent,
                )
                preprocessing_runtime = time.perf_counter() - started

                started = time.perf_counter()
                reduced_grasp_route, reduced_grasp_score = grasp_orienteering(
                    reduced,
                    iterations=grasp_iterations,
                    seed=seed + selected_index * 1_000_000 + index,
                )
                reduced_grasp_runtime = time.perf_counter() - started

                results: list[tuple[str, float, float, float, int]] = [
                    (
                        "grasp_full",
                        full_grasp_score,
                        full_grasp_runtime,
                        0.0,
                        len(instance.vertices),
                    ),
                    (
                        f"gnn_top_{top_k_percent:g}_grasp",
                        reduced_grasp_score,
                        preprocessing_runtime + reduced_grasp_runtime,
                        preprocessing_runtime,
                        len(reduced.vertices),
                    ),
                ]
                if use_exact:
                    assert full_exact is not None
                    started = time.perf_counter()
                    reduced_exact = _solve_exact(reduced)
                    reduced_exact_runtime = time.perf_counter() - started
                    results.extend(
                        [
                            (
                                "exact_full",
                                reference_score,
                                full_exact_runtime,
                                0.0,
                                len(instance.vertices),
                            ),
                            (
                                f"gnn_top_{top_k_percent:g}_exact",
                                reduced_exact["objective"],
                                preprocessing_runtime + reduced_exact_runtime,
                                preprocessing_runtime,
                                len(reduced.vertices),
                            ),
                        ]
                    )

                plot_solutions = [
                    ("grasp", full_grasp_route),
                    ("gnn_grasp", reduced_grasp_route),
                ]
                faded_nodes = set(instance.vertices) - set(reduced.vertices)
                faded_nodes_by_solution = {"gnn_grasp": faded_nodes}
                if full_exact is not None:
                    assert reduced_exact is not None
                    plot_solutions.append(("exact", full_exact["route"]))
                    plot_solutions.append(("gnn_exact", reduced_exact["route"]))
                    faded_nodes_by_solution["gnn_exact"] = faded_nodes
                if should_generate_plots:
                    selector_directory = (
                        "all"
                        if selected_model == "all"
                        else f"tmax_{model_tmax:g}_nodes_{node_count}"
                    )
                    plot_directory = (
                        experiment_dir
                        / "plots"
                        / selector_directory
                        / test_dir.relative_to(
                            experiment_dir / "instances" / "testing"
                        )
                        / Path(instance_name).with_suffix("")
                    )
                    for plot_path in plot_all_solutions(
                        instance_path,
                        plot_directory,
                        plot_solutions,
                        titles={
                            "grasp": "GRASP",
                            "exact": "Exact",
                            "gnn_grasp": "GNN-pruned GRASP",
                            "gnn_exact": "GNN-pruned exact",
                        },
                        faded_nodes_by_solution=faded_nodes_by_solution,
                    ):
                        print(f"Saved plot {plot_path}")

                for method, objective, runtime, preprocessing, retained_nodes in results:
                    rows.append(
                        ComparisonRow(
                            node_count=node_count,
                            tmax=tmax,
                            model_selector=name,
                            instance=instance_name,
                            method=method,
                            objective=objective,
                            runtime_seconds=runtime,
                            solver_runtime_seconds=runtime - preprocessing,
                            gnn_pruning_runtime_seconds=preprocessing,
                            gap_percent=(
                                _gap_percent(reference_score, objective)
                                if gap_reference != "none"
                                else None
                            ),
                            gap_reference=gap_reference,
                            reference_exact_optimal=exact_optimal,
                            retained_nodes=retained_nodes,
                        )
                    )
                print(
                    f"{name}, n={node_count}: compared "
                    f"test instance {index + 1}/{len(records)}"
                )

    _write_csv(experiment_dir / "comparison.csv", rows)
    grouped: dict[str, list[ComparisonRow]] = defaultdict(list)
    for row in rows:
        grouped[f"{row['model_selector']}/{row['node_count']}/{row['method']}"].append(
            row
        )
    summary = {
        group: {
            "mean_runtime_seconds": sum(row["runtime_seconds"] for row in results)
            / len(results),
            "mean_gap_percent": _mean_gap(results),
        }
        for group, results in grouped.items()
    }
    summary_path = experiment_dir / "comparison_summary.json"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary, summary_path)
    return rows


def _mean_gap(rows: list[ComparisonRow]) -> float | None:
    gaps = [row["gap_percent"] for row in rows if row["gap_percent"] is not None]
    return sum(gaps) / len(gaps) if gaps else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default="settings/experiment.json")
    parser.add_argument("--device", default="cpu", help="e.g. cpu or cuda")
    parser.add_argument(
        "--selector",
        default=None,
        help="legacy shortcut selecting both model and matching test size",
    )
    parser.add_argument(
        "--model-selector",
        default="all",
        help="model to use: 'all' or a category such as tmax=2,n=100",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        action="append",
        help="test node count; repeat for multiple sizes, or omit for all sizes",
    )
    parser.add_argument(
        "--test-selector",
        default=None,
        help=(
            "test category such as tmax=2,n=32; use this for an exact generated "
            "test category, or --test-size to select by size"
        ),
    )
    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plots",
        dest="generate_plots",
        action="store_true",
        help="save example-style plots for every compared test instance",
    )
    plot_group.add_argument(
        "--no-plots",
        dest="generate_plots",
        action="store_false",
        help="skip per-instance plot generation",
    )
    parser.set_defaults(generate_plots=None)
    args = parser.parse_args(argv)
    rows = compare_pruned_solutions(
        args.settings,
        args.device,
        args.selector,
        model_selector=args.model_selector if args.selector is None else None,
        test_sizes=args.test_size if args.selector is None else None,
        test_selector=args.test_selector if args.selector is None else None,
        generate_plots=args.generate_plots,
    )
    print(f"Wrote {len(rows)} comparison rows.")


if __name__ == "__main__":
    main()
