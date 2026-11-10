"""Kør valgte eksperimentstrin og genbrug artefakter fra tidligere trin."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from main.op_gnn.configuration import (
    DEFAULT_SETTINGS_PATH,
    configured_path,
    load_settings,
)
from main.op_gnn.dataset_creation import create_training_dataset
from main.op_gnn.evaluation import (
    add_percentage_gaps,
    evaluate_gat_exact,
    summarize_comparison,
)
from main.op_gnn.grasp_iteration_analysis import (
    build_grasp_iteration_analysis,
    build_grasp_solution_count_analysis,
    build_grasp_visited_points_analysis,
    plot_grasp_iteration_analysis,
    plot_grasp_solution_count_analysis,
    plot_grasp_visited_points_analysis,
)
from main.op_gnn.gat_training import train_gat
from main.op_gnn.scenario_generation import (
    generate_scenario_groups,
)
from main.op_gnn.scenario_loading import (
    load_scenarios,
    select_scenarios,
    split_scenario_files,
)
from main.op_gnn.solvers.exact import solve_instance_exact
from main.op_gnn.solvers.grasp import solve_instance_grasp
from main.op_gnn.vertex_pruning import load_gat_model
from main.setup.solver_time_limit import (
    SolverTimeLimitExceeded,
    run_with_timeout,
)
from main.setup.load_instance import Instance
from main.setup.grasp_solver import run_grasp_with_unique_solutions


STAGE_ORDER = (
    "scenarios",
    "solve",
    "grasp_analysis",
    "grasp_test",
    "grasp_count",
    "dataset",
    "train",
    "evaluate",
    "plot",
)
DEFAULT_ALL_STAGES = tuple(
    stage for stage in STAGE_ORDER
    if stage not in {"grasp_analysis", "grasp_test", "grasp_count"}
)
AVAILABLE_SOLVERS = {"exact", "grasp"}
AVAILABLE_SUBTOUR_CONSTRAINTS = {"mtz", "lazy_sec"}


def _importance_thresholds(settings: dict) -> list[float]:
    """Expand the configured threshold list or numeric sequence."""
    configured = settings["plotting"].get(
        "importance_thresholds",
        [index / 10 for index in range(11)],
    )
    if isinstance(configured, list):
        return configured
    if not isinstance(configured, dict) or configured.get("function") != "sequence":
        raise ValueError(
            "plotting.importance_thresholds must be a list or a sequence object."
        )
    start = configured.get("start")
    stop = configured.get("stop")
    step = configured.get("step")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        for value in (start, stop, step)
    ) or step <= 0 or start > stop:
        raise ValueError(
            "importance_thresholds sequence requires finite start/stop values "
            "with start <= stop and a positive step."
        )
    thresholds = []
    current = float(start)
    while current <= stop + step * 1e-9:
        thresholds.append(round(min(current, float(stop)), 12))
        current += step
    return thresholds


def _configured_solvers(settings: dict, split_name: str) -> list[str]:
    """Return and validate the solvers selected for one scenario split."""
    solve_settings = settings["solver_selection"].get("solve", {})
    selected = solve_settings.get(split_name, ["exact", "grasp"])
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(solver, str) for solver in selected)
    ):
        raise ValueError(
            f"solver_selection.solve.{split_name} must be a non-empty list."
        )
    if len(selected) != len(set(selected)) or not set(selected) <= AVAILABLE_SOLVERS:
        raise ValueError(
            f"solver_selection.solve.{split_name} may contain each of "
            "'exact' and 'grasp' at most once."
        )
    return selected


def _grasp_settings(settings: dict, split_name: str) -> dict:
    """Return shared GRASP settings with optional split-specific overrides."""
    shared = settings["grasp"]
    overrides = shared.get(split_name, {})
    if not isinstance(overrides, dict):
        raise ValueError(f"grasp.{split_name} must be an object.")
    resolved = {
        key: value
        for key, value in shared.items()
        if key not in {"training", "testing"}
    }
    resolved.update(overrides)
    return resolved


def _validate_solver_dependencies(settings: dict, selected_stages: list[str]) -> None:
    """Fail early if selected downstream stages require solvers that will not run."""
    time_limit_seconds = settings.get("solver_time_limit_seconds")
    if {"solve", "evaluate"} & set(selected_stages) and (
        time_limit_seconds is not None
        and (
        not isinstance(time_limit_seconds, (int, float))
        or isinstance(time_limit_seconds, bool)
        or not math.isfinite(time_limit_seconds)
        or time_limit_seconds <= 0.0
        )
    ):
        raise ValueError(
            "solver_time_limit_seconds must be null or a finite positive number."
        )
    subtour_constraints = settings.get("exact_solver", {}).get(
        "subtour_constraints",
        "lazy_sec",
    )
    if subtour_constraints not in AVAILABLE_SUBTOUR_CONSTRAINTS:
        raise ValueError(
            "exact_solver.subtour_constraints must be either 'mtz' or 'lazy_sec'."
        )
    solvers_by_split = {
        split_name: set(_configured_solvers(settings, split_name))
        for split_name in ("training", "testing")
    }
    if "dataset" in selected_stages:
        training_source = settings["solver_selection"]["training_source"]
        required_source = {
            "exact": "exact",
            "k_best_grasp": "grasp",
        }.get(training_source)
        if required_source is None:
            raise ValueError(
                "solver_selection.training_source must be 'exact' or "
                "'k_best_grasp'."
            )
        if required_source not in solvers_by_split["training"]:
            raise ValueError(
                f"The dataset stage uses {training_source!r}, but "
                f"solver_selection.solve.training does not include "
                f"{required_source!r}."
            )
    if "evaluate" in selected_stages:
        evaluation_methods = settings["solver_selection"]["evaluation"]
        valid_methods = {"exact", "grasp", "gat_exact"}
        if (
            not isinstance(evaluation_methods, list)
            or not evaluation_methods
            or any(not isinstance(method, str) for method in evaluation_methods)
            or len(evaluation_methods) != len(set(evaluation_methods))
            or not set(evaluation_methods) <= valid_methods
        ):
            raise ValueError(
                "solver_selection.evaluation must be a non-empty list containing "
                "unique values from 'exact', 'grasp', and 'gat_exact'."
            )
        for method in ("exact", "grasp"):
            if (
                method in evaluation_methods
                and method not in solvers_by_split["testing"]
            ):
                raise ValueError(
                    f"Evaluation includes {method!r}, but "
                    f"solver_selection.solve.testing does not include it."
                )
        if not ({"exact", "grasp"} & set(evaluation_methods)):
            raise ValueError(
                "Evaluation needs 'exact' or 'grasp' as a comparison reference."
            )
    needs_gat_pruning = (
        "evaluate" in selected_stages
        and "gat_exact" in settings["solver_selection"]["evaluation"]
    ) or (
        "plot" in selected_stages
        and settings["plotting"]["enabled"]
        and settings["plotting"]["split"] in {"training", "both"}
    )
    if needs_gat_pruning:
        pruning_settings = settings["pruning"]
        pruning_method = pruning_settings.get("method", "percentage")
        if pruning_method not in {"percentage", "threshold", "elbow"}:
            raise ValueError(
                "pruning.method must be 'percentage', 'threshold', or 'elbow'."
            )
        if pruning_method == "percentage":
            percentage = pruning_settings.get("k")
            if (
                not isinstance(percentage, (int, float))
                or isinstance(percentage, bool)
                or not math.isfinite(percentage)
                or not 0 <= percentage <= 100
            ):
                raise ValueError(
                    "pruning.k must be a number between 0 and 100 when "
                    "pruning.method is 'percentage'."
                )
        elif pruning_method == "threshold":
            threshold = pruning_settings.get("importance_threshold")
            if (
                not isinstance(threshold, (int, float))
                or isinstance(threshold, bool)
                or not math.isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise ValueError(
                    "pruning.importance_threshold must be a number between "
                    "0 and 1 when pruning.method is 'threshold'."
                )
        else:
            elbow_weighting = pruning_settings.get("elbow_weighting", {})
            if not isinstance(elbow_weighting, dict):
                raise ValueError("pruning.elbow_weighting must be an object.")
            if elbow_weighting.get("function", "power") not in {
                "linear",
                "power",
                "exponential",
            }:
                raise ValueError(
                    "pruning.elbow_weighting.function must be linear, power, "
                    "or exponential."
                )
            for name, condition in (
                (
                    "strength",
                    lambda value: value >= 0,
                ),
                (
                    "exponent",
                    lambda value: value > 0,
                ),
            ):
                value = elbow_weighting.get(name, 1.0)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or not condition(value)
                ):
                    raise ValueError(
                        f"pruning.elbow_weighting.{name} is invalid."
                    )
    if "plot" in selected_stages and settings["plotting"]["split"] in {
        "training",
        "both",
    }:
        if not ({"exact", "grasp"} & solvers_by_split["training"]):
            raise ValueError(
                "Training plots need an Exact or GRASP result as their score "
                "reference; include one in solver_selection.solve.training."
            )
    if {"grasp_analysis", "grasp_test", "grasp_count"} & set(selected_stages):
        analysis_settings = settings["grasp_analysis"]
        fields = (
            ("iterations", "k_values")
            if {"grasp_analysis", "grasp_count"} & set(selected_stages)
            else ("iterations",)
        )
        for field in fields:
            values = analysis_settings[field]
            if (
                not isinstance(values, list)
                or not values
                or any(type(value) is not int or value <= 0 for value in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(
                    f"grasp_analysis.{field} must be a non-empty list of "
                    "unique positive integers."
                )
        if analysis_settings["split"] not in {"training", "testing"}:
            raise ValueError(
                "grasp_analysis.split must be either 'training' or 'testing'."
            )
        analysis_selection = analysis_settings.get("selection", {"mode": "all"})
        if not isinstance(analysis_selection, dict):
            raise ValueError("grasp_analysis.selection must be an object.")
        if analysis_selection.get("mode") not in {"all", "criteria"}:
            raise ValueError(
                "grasp_analysis.selection.mode must be 'all' or 'criteria'."
            )
        selected_basis = analysis_selection.get("tmax_basis")
        if selected_basis not in {None, "endpoint_distance", "map_size"}:
            raise ValueError(
                "grasp_analysis.selection.tmax_basis must be "
                "'endpoint_distance', 'map_size', or null."
            )
        instance_ids = analysis_selection.get("instance_ids", [])
        if (
            not isinstance(instance_ids, list)
            or any(not isinstance(instance_id, str) for instance_id in instance_ids)
            or len(instance_ids) != len(set(instance_ids))
        ):
            raise ValueError(
                "grasp_analysis.selection.instance_ids must be a list of "
                "unique strings."
            )
        for field in ("node_counts", "tmax_ratios"):
            values = analysis_selection.get(field, [])
            if not isinstance(values, list):
                raise ValueError(
                    f"grasp_analysis.selection.{field} must be a list."
                )
            if field == "node_counts" and any(
                type(value) is not int or value <= 0 for value in values
            ):
                raise ValueError(
                    "grasp_analysis.selection.node_counts must contain "
                    "positive integers."
                )
            if field == "tmax_ratios" and any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
                for value in values
            ):
                raise ValueError(
                    "grasp_analysis.selection.tmax_ratios must contain "
                    "positive numbers."
                )
        if (
            analysis_selection["mode"] == "criteria"
            and not instance_ids
            and not analysis_selection.get("node_counts")
            and not analysis_selection.get("tmax_ratios")
            and selected_basis is None
        ):
            raise ValueError(
                "grasp_analysis.selection in criteria mode requires at least "
                "one instance ID, node count, tmax ratio, or tmax basis."
            )
    if "scenarios" in selected_stages:
        scenario_settings = settings["scenario"]
        tmax_basis = scenario_settings.get("tmax_basis", "endpoint_distance")
        if tmax_basis not in {"endpoint_distance", "map_size"}:
            raise ValueError(
                "scenario.tmax_basis must be either 'endpoint_distance' "
                "or 'map_size'."
            )
        if scenario_settings["map_size"] <= 0:
            raise ValueError("scenario.map_size must be positive.")


def _scenario_sets(settings: dict) -> tuple[list, list]:
    """Generér eller indlæs scenarier og anvend de konfigurerede datasætudvalg."""
    scenario_settings = settings["scenario"]
    if scenario_settings["mode"] == "generate":
        node_counts = (
            scenario_settings["node_counts"]
            if "node_counts" in scenario_settings
            else [scenario_settings["node_count"]]
        )
        tmax_ratios = (
            scenario_settings["tmax_ratios"]
            if "tmax_ratios" in scenario_settings
            else [scenario_settings["tmax_ratio"]]
        )
        training_files = generate_scenario_groups(
            configured_path(scenario_settings["training_directory"]),
            scenario_settings["training_count"],
            node_counts,
            tmax_ratios,
            scenario_settings["map_size"],
            scenario_settings["seed"],
            "train",
            scenario_settings.get("tmax_basis", "endpoint_distance"),
        )
        testing_files = generate_scenario_groups(
            configured_path(scenario_settings["testing_directory"]),
            scenario_settings["testing_count"],
            node_counts,
            tmax_ratios,
            scenario_settings["map_size"],
            scenario_settings["seed"] + scenario_settings["training_count"],
            "test",
            scenario_settings.get("tmax_basis", "endpoint_distance"),
        )
    else:
        training_files, testing_files = split_scenario_files(
            configured_path(scenario_settings["training_directory"]),
            configured_path(scenario_settings["testing_directory"]),
            configured_path(scenario_settings["input_directory"]),
            scenario_settings["split_method"],
            scenario_settings["train_ratio"],
            scenario_settings["seed"],
        )
    training = select_scenarios(
        load_scenarios(training_files),
        scenario_settings["training_selection"],
        scenario_settings.get("tmax_basis", "endpoint_distance"),
        scenario_settings["map_size"],
    )
    testing = select_scenarios(
        load_scenarios(testing_files),
        scenario_settings["testing_selection"],
        scenario_settings.get("tmax_basis", "endpoint_distance"),
        scenario_settings["map_size"],
    )
    return training, testing


def _run_scenario_stage(settings: dict, manifest_path: Path) -> None:
    """Klargør scenarie-filer én gang og gem den faste train/test-opdeling."""
    action = (
        "Generating"
        if settings["scenario"]["mode"] == "generate"
        else "Loading"
    )
    print(f"[scenarios] {action} training and testing scenarios...", flush=True)
    training, testing = _scenario_sets(settings)
    print(
        f"[scenarios] Selected {len(training)} training and {len(testing)} "
        "testing scenarios.",
        flush=True,
    )
    scenario_settings = settings["scenario"]
    if scenario_settings["mode"] == "generate":
        # De genererede filnavne følger instans-ID'et, og ligger i de valgte mapper.
        training_directory = configured_path(scenario_settings["training_directory"])
        testing_directory = configured_path(scenario_settings["testing_directory"])
        training_records = [
            {"instance_id": instance_id, "path": str(training_directory / f"{instance_id}.txt")}
            for instance_id, _ in training
        ]
        testing_records = [
            {"instance_id": instance_id, "path": str(testing_directory / f"{instance_id}.txt")}
            for instance_id, _ in testing
        ]
    else:
        # Indlæsning genbruger den reproducerbare opdeling og registrerer kildefiler.
        training_records = []
        testing_records = []
        training_files, testing_files = split_scenario_files(
            configured_path(scenario_settings["training_directory"]),
            configured_path(scenario_settings["testing_directory"]),
            configured_path(scenario_settings["input_directory"]),
            scenario_settings["split_method"],
            scenario_settings["train_ratio"],
            scenario_settings["seed"],
        )
        training_selected = {instance_id for instance_id, _ in training}
        testing_selected = {instance_id for instance_id, _ in testing}
        training_records = [
            {"instance_id": path.stem, "path": str(path)}
            for path in training_files
            if path.stem in training_selected
        ]
        testing_records = [
            {"instance_id": path.stem, "path": str(path)}
            for path in testing_files
            if path.stem in testing_selected
        ]

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {"training": training_records, "testing": testing_records},
            indent=2,
        ),
        encoding="utf-8",
    )


def _load_scenario_manifest(manifest_path: Path) -> dict:
    """Læs den scenarieopdeling, som skal genbruges af et uafhængigt trin."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _load_scenarios(
    records: list[dict[str, str]],
) -> list[tuple[str, Instance]]:
    """Genindlæs instansobjekterne ud fra de gemte filstier."""
    loaded = load_scenarios([Path(record["path"]) for record in records])
    return [
        (record["instance_id"], instance)
        for record, (_, instance) in zip(records, loaded)
    ]


def _solve_scenarios(
    scenarios: list[tuple[str, Instance]],
    records: list[dict[str, str]],
    split_name: str,
    settings: dict,
    results_directory: Path,
) -> list[dict]:
    """Løs et split og gem et selvstændigt, genindlæseligt resultat pr. instans."""
    split_directory = results_directory / split_name
    split_directory.mkdir(parents=True, exist_ok=True)
    scenario_paths = {record["instance_id"]: record["path"] for record in records}
    grasp_settings = _grasp_settings(settings, split_name)
    selected_solvers = _configured_solvers(settings, split_name)
    exact_solver_settings = settings.get("exact_solver", {})
    subtour_constraints = exact_solver_settings.get(
        "subtour_constraints",
        "lazy_sec",
    )
    time_limit_seconds = settings.get("solver_time_limit_seconds")
    solved_instances = []

    for index, (instance_id, instance) in enumerate(scenarios):
        result_path = split_directory / f"{instance_id}.json"
        solve_parameters = {
            "solvers": selected_solvers,
            "exact_solver": (
                {"subtour_constraints": subtour_constraints}
                if "exact" in selected_solvers
                else None
            ),
            "instance": {
                "vertices": [
                    [node, list(coordinates)]
                    for node, coordinates in instance.vertices.items()
                ],
                "scores": [
                    [node, score]
                    for node, score in instance.scores.items()
                ],
                "source": instance.source,
                "sink": instance.sink,
                "budget": instance.budget,
            },
            "grasp": {
                "iterations": grasp_settings["iterations"],
                "alpha": grasp_settings["alpha"],
                "k": grasp_settings["k"],
                "seed": grasp_settings["seed"] + index,
                "runtime_measurement": "total_run",
            } if "grasp" in selected_solvers else None,
        }
        if time_limit_seconds is not None:
            solve_parameters["solver_time_limit_seconds"] = time_limit_seconds
        if result_path.exists():
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            required_fields = {"score", "route", "length", "remaining_budget", "runtime"}

            def has_solver_outcome(solver: str) -> bool:
                result = saved.get(solver)
                if (
                    isinstance(result, dict)
                    and required_fields.issubset(result)
                    and (
                        solver != "grasp"
                        or isinstance(result.get("best_solutions"), list)
                    )
                ):
                    return True
                skipped = saved.get("skipped_solvers", {}).get(solver)
                return (
                    isinstance(skipped, dict)
                    and skipped.get("reason") == "time_limit_exceeded"
                    and skipped.get("time_limit_seconds") == time_limit_seconds
                )

            is_complete = (
                saved.get("instance_id") == instance_id
                and saved.get("instance_file") == scenario_paths[instance_id]
                and all(has_solver_outcome(solver) for solver in selected_solvers)
            )
            saved_parameters = saved.get("solve_parameters")
            if is_complete and saved_parameters == solve_parameters:
                print(
                    f"[solve] Reusing saved {split_name} result "
                    f"{index + 1}/{len(scenarios)}: {instance_id}",
                    flush=True,
                )
                solved_instances.append(saved)
                continue

        print(
            f"[solve] Running {', '.join(selected_solvers)} for {split_name} "
            f"instance {index + 1}/{len(scenarios)}: {instance_id}",
            flush=True,
        )
        solved = {
            "instance_id": instance_id,
            "instance_file": scenario_paths[instance_id],
            "solve_parameters": solve_parameters,
        }
        skipped_solvers = {}
        if "exact" in selected_solvers:
            try:
                exact_result = solve_instance_exact(
                    instance,
                    subtour_constraints,
                    time_limit_seconds,
                )
            except SolverTimeLimitExceeded as exc:
                skipped_solvers["exact"] = {
                    "reason": "time_limit_exceeded",
                    "runtime_seconds": exc.runtime_seconds,
                    "time_limit_seconds": time_limit_seconds,
                }
                print(
                    f"[solve] Skipping exact result for {instance_id}: "
                    f"time limit exceeded after {exc.runtime_seconds:.3f}s.",
                    flush=True,
                )
            else:
                exact_result["instance"] = instance_id
                solved["exact"] = exact_result
        if "grasp" in selected_solvers:
            try:
                solved["grasp"] = run_with_timeout(
                    lambda: solve_instance_grasp(
                        instance,
                        iterations=grasp_settings["iterations"],
                        alpha=grasp_settings["alpha"],
                        k=grasp_settings["k"],
                        seed=grasp_settings["seed"] + index,
                        time_limit_seconds=None,
                    ),
                    time_limit_seconds,
                )
            except SolverTimeLimitExceeded as exc:
                skipped_solvers["grasp"] = {
                    "reason": "time_limit_exceeded",
                    "runtime_seconds": exc.runtime_seconds,
                    "time_limit_seconds": time_limit_seconds,
                }
                print(
                    f"[solve] Skipping grasp result for {instance_id}: "
                    f"time limit exceeded after {exc.runtime_seconds:.3f}s.",
                    flush=True,
                )
        if skipped_solvers:
            solved["skipped_solvers"] = skipped_solvers
        solved_instances.append(solved)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=split_directory,
            prefix=f".{instance_id}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(json.dumps(solved, indent=2))
        os.replace(temporary_path, result_path)
    return solved_instances


def _load_solved_instances(
    results_directory: Path,
    split_name: str,
    instance_ids: set[str] | None = None,
) -> list[dict]:
    """Læs resultater fra et tidligere solve-trin uden at køre solverne igen."""
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((results_directory / split_name).glob("*.json"))
        if instance_ids is None or path.stem in instance_ids
    ]


def _run_solve_stage(
    settings: dict,
    manifest: dict,
    results_directory: Path,
) -> None:
    """Run the configured solvers for each saved scenario split."""
    for split_name in ("training", "testing"):
        records = manifest[split_name]
        selected_solvers = _configured_solvers(settings, split_name)
        print(
            f"[solve] Preparing {split_name} split ({len(records)} instances); "
            f"solvers: {', '.join(selected_solvers)}...",
            flush=True,
        )
        scenarios = _load_scenarios(records)
        _solve_scenarios(
            scenarios,
            records,
            split_name,
            settings,
            results_directory,
        )


def _run_dataset_stage(
    settings: dict,
    manifest: dict,
    results_directory: Path,
    dataset_path: Path,
) -> list[dict]:
    """Opret datasættet fra allerede gemte resultater og udvalgte træningsinstanser."""
    print("[dataset] Selecting solved training instances...", flush=True)
    training_scenarios = _load_scenarios(manifest["training"])
    training_subset = select_scenarios(
        training_scenarios,
        settings["training_subset"],
        settings["scenario"].get("tmax_basis", "endpoint_distance"),
        settings["scenario"]["map_size"],
    )
    selected_ids = {instance_id for instance_id, _ in training_subset}
    instance_by_id = dict(training_scenarios)
    selected_solutions = [
        {
            **solved,
            "instance_object": instance_by_id[solved["instance_id"]],
        }
        for solved in _load_solved_instances(
            results_directory,
            "training",
            selected_ids,
        )
        if solved["instance_id"] in selected_ids
    ]
    training_source = settings["solver_selection"]["training_source"]
    source_solver = "exact" if training_source == "exact" else "grasp"
    missing_source = [
        solved["instance_id"]
        for solved in selected_solutions
        if source_solver not in solved
    ]
    if missing_source:
        raise ValueError(
            f"Training source {training_source!r} is missing solver results for: "
            f"{', '.join(missing_source)}."
        )
    examples = create_training_dataset(
        selected_solutions,
        training_source,
        _grasp_settings(settings, "training")["k"],
        settings["scenario"]["map_size"],
        _grasp_settings(settings, "training").get("tau", 50.0),
    )
    print(
        f"[dataset] Created {len(examples)} training examples.",
        flush=True,
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return examples


def _run_training_stage(
    settings: dict,
    dataset_path: Path,
    model_path: Path,
    metadata_path: Path,
) -> dict:
    """Træn en GAT-model fra et datasæt, der allerede er oprettet."""
    examples = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"[train] Training on {len(examples)} examples...", flush=True)
    selected_ids = sorted({example["instance_id"] for example in examples})
    metadata = train_gat(
        examples,
        settings["gat"],
        settings["solver_selection"]["training_source"],
        _grasp_settings(settings, "training")["k"],
        selected_ids,
        dataset_path,
        model_path,
        metadata_path,
    )
    if not settings.get("keep_training_dataset", True):
        dataset_path.unlink()
        print("[train] Removed training dataset after successful training.", flush=True)
    return metadata


def _persist_evaluation(
    scenarios: list[tuple[str, Instance]],
    solved_instances: list[dict],
    settings: dict,
    model_path: Path,
    results_directory: Path,
) -> list[dict]:
    """Beregn valgte testmetoder og gem mål/gab både per instans og samlet."""
    scenario_by_id = dict(scenarios)
    evaluation_methods = settings["solver_selection"]["evaluation"]
    gat_settings = settings["gat"]
    pruning_settings = settings["pruning"]
    subtour_constraints = settings.get("exact_solver", {}).get(
        "subtour_constraints",
        "lazy_sec",
    )
    comparison = []
    evaluation_manifest_instances = []
    skipped_evaluation_instances = []
    evaluation_reference_methods = set(evaluation_methods) & {"exact", "grasp"}
    eligible_solved_instances = []
    for solved in solved_instances:
        skipped_solvers = solved.get("skipped_solvers", {})
        timed_out_solvers = sorted(
            solver
            for solver in evaluation_reference_methods
            if skipped_solvers.get(solver, {}).get("reason")
            == "time_limit_exceeded"
        )
        if timed_out_solvers:
            skipped_evaluation_instances.append(
                {
                    "instance_id": solved["instance_id"],
                    "reason": "solver_time_limit_exceeded",
                    "timed_out_solvers": timed_out_solvers,
                }
            )
            print(
                f"[evaluate] Skipping {solved['instance_id']}: "
                f"{', '.join(timed_out_solvers)} exceeded the solve time limit.",
                flush=True,
            )
            continue
        eligible_solved_instances.append(solved)

    gat_model = (
        load_gat_model(str(model_path), gat_settings)
        if "gat_exact" in evaluation_methods and eligible_solved_instances
        else None
    )

    for solved in eligible_solved_instances:
        instance_id = solved["instance_id"]
        print(
            f"[evaluate] Testing instance "
            f"{len(comparison) + 1}/{len(solved_instances)}: {instance_id}",
            flush=True,
        )
        results = {}
        if "exact" in evaluation_methods:
            if "exact" not in solved:
                raise ValueError(
                    f"Exact result is missing for evaluation instance {instance_id}."
                )
            results["exact"] = solved["exact"]
        if "grasp" in evaluation_methods:
            if "grasp" not in solved:
                raise ValueError(
                    f"GRASP result is missing for evaluation instance {instance_id}."
                )
            results["grasp"] = solved["grasp"]
        if "gat_exact" in evaluation_methods:
            if gat_model is None:
                raise RuntimeError("GAT model was not loaded for evaluation.")
            try:
                evaluation_kwargs = {
                    "pruning_method": pruning_settings.get("method", "percentage"),
                    "importance_threshold": pruning_settings.get(
                        "importance_threshold"
                    ),
                }
                if pruning_settings.get("elbow_weighting") is not None:
                    evaluation_kwargs["elbow_weighting"] = pruning_settings[
                        "elbow_weighting"
                    ]
                if settings.get("solver_time_limit_seconds") is not None:
                    evaluation_kwargs["time_limit_seconds"] = settings[
                        "solver_time_limit_seconds"
                    ]
                results["gat_exact"] = evaluate_gat_exact(
                    scenario_by_id[instance_id],
                    gat_model,
                    pruning_settings.get("k"),
                    settings["scenario"]["map_size"],
                    subtour_constraints,
                    **evaluation_kwargs,
                )
            except SolverTimeLimitExceeded as exc:
                skipped_evaluation_instances.append(
                    {
                        "instance_id": instance_id,
                        "reason": "solver_time_limit_exceeded",
                        "timed_out_solvers": ["gat_exact"],
                        "runtime_seconds": exc.runtime_seconds,
                    }
                )
                print(
                    f"[evaluate] Skipping {instance_id}: gat_exact exceeded "
                    "the solver time limit.",
                    flush=True,
                )
                continue
            gat_result = results["gat_exact"]
            evaluation_manifest_instances.append(
                {
                    "instance_id": instance_id,
                    "pruned_node_count": gat_result["pruned_node_count"],
                    "pruned_nodes": gat_result["removed_nodes"],
                    "node_importance": {
                        str(node): importance
                        for node, importance in gat_result["node_importance"].items()
                    },
                }
            )
        results = add_percentage_gaps(results)
        solved.update(results)
        (results_directory / "testing" / f"{instance_id}.json").write_text(
            json.dumps(solved, indent=2),
            encoding="utf-8",
        )
        comparison.append(
            {
                "instance_id": instance_id,
                "methods": {
                    method: {
                        "runtime": result["runtime"],
                        "objective_score": result["score"],
                        "remaining_budget": result["remaining_budget"],
                        "gap_percent": result["gap_percent"],
                    }
                    for method, result in results.items()
                },
            }
        )
    comparison_output = {
        "gap_reference": "exact" if "exact" in evaluation_methods else "grasp",
        "summary": (
            summarize_comparison(comparison)
            if comparison
            else {"instance_count": 0, "methods": {}}
        ),
        "instances": comparison,
        "skipped_instances": skipped_evaluation_instances,
    }
    (results_directory / "comparison.json").write_text(
        json.dumps(comparison_output, indent=2),
        encoding="utf-8",
    )
    if "gat_exact" in evaluation_methods:
        evaluation_manifest = {
            "method": "gat_exact",
            "pruning": {
                "method": pruning_settings.get("method", "percentage"),
                "k": pruning_settings.get("k"),
                "importance_threshold": pruning_settings.get(
                    "importance_threshold"
                ),
            },
            "instances": evaluation_manifest_instances,
        }
        (results_directory / "evaluation_manifest.json").write_text(
            json.dumps(evaluation_manifest, indent=2),
            encoding="utf-8",
        )
    return comparison


def _selected_split(
    split_name: str,
    manifest: dict,
    settings: dict,
    results_directory: Path,
) -> tuple[list[tuple[str, Instance]], list[dict]]:
    """Indlæs de gemte scenarier og resultater for et plottrin."""
    scenarios = _load_scenarios(manifest[split_name])
    solved_by_id = {
        solved["instance_id"]: solved
        for solved in _load_solved_instances(results_directory, split_name)
    }
    plot_settings = settings["plotting"]
    selected_ids = set(plot_settings["instance_ids"])
    if selected_ids:
        scenarios = [
            scenario for scenario in scenarios if scenario[0] in selected_ids
        ]
    return scenarios, [solved_by_id[instance_id] for instance_id, _ in scenarios]


def _run_plot_stage(
    settings: dict,
    manifest: dict,
    model_path: Path,
    results_directory: Path,
    plots_directory: Path,
) -> None:
    """Tegn kun valgte split efter at deres løsninger er gemt."""
    if not settings["plotting"]["enabled"]:
        return
    from main.op_gnn.plotting import plot_solutions
    from main.op_gnn.plotting import plot_exact_route_retention_by_threshold
    from main.op_gnn.plotting import plot_importance_score_distribution
    from main.op_gnn.plotting import plot_node_importance_by_threshold
    from main.op_gnn.plotting import plot_average_node_importance_by_threshold
    from main.op_gnn.plotting import plot_solution_score_runtime_boxplots

    selected_split = settings["plotting"]["split"]
    split_names = (
        ("training", "testing")
        if selected_split == "both"
        else (selected_split,)
    )
    for split_name in split_names:
        scenarios, solved_instances = _selected_split(
            split_name,
            manifest,
            settings,
            results_directory,
        )
        gat_model = (
            load_gat_model(str(model_path), settings["gat"])
            if split_name == "training" and scenarios
            else None
        )
        if settings["plotting"].get("individual_instances", True):
            for index, (instance_id, instance) in enumerate(scenarios, start=1):
                print(
                    f"[plot] {split_name} instance "
                    f"{index}/{len(scenarios)}: {instance_id}",
                    flush=True,
                )
                solved = next(
                    result for result in solved_instances
                    if result["instance_id"] == instance_id
                )
                if split_name == "training":
                    if gat_model is None:
                        raise RuntimeError("GAT model was not loaded for training plots.")
                    solved["gat_exact"] = evaluate_gat_exact(
                        instance,
                        gat_model,
                        settings["pruning"].get("k"),
                        settings["scenario"]["map_size"],
                        settings.get("exact_solver", {}).get(
                            "subtour_constraints",
                            "lazy_sec",
                        ),
                        pruning_method=settings["pruning"].get(
                            "method",
                            "percentage",
                        ),
                        importance_threshold=settings["pruning"].get(
                            "importance_threshold"
                        ),
                        elbow_weighting=settings["pruning"].get(
                            "elbow_weighting"
                        ),
                    )
                    gap_results = {
                        method: solved[method]
                        for method in ("exact", "grasp")
                        if method in solved
                    }
                    gap_results["gat_exact"] = solved["gat_exact"]
                    add_percentage_gaps(gap_results)
                    (results_directory / "training" / f"{instance_id}.json").write_text(
                        json.dumps(solved, indent=2),
                        encoding="utf-8",
                    )
                plot_solutions(
                    instance_id,
                    instance,
                    solved,
                    plots_directory / split_name,
                )
    if "testing" in split_names:
        comparison_path = results_directory / "comparison.json"
        if comparison_path.exists():
            plot_solution_score_runtime_boxplots(
                json.loads(comparison_path.read_text(encoding="utf-8")),
                plots_directory / "testing" / "solution_score_runtime_boxplots.png",
            )
        all_testing_scenarios = _load_scenarios(manifest["testing"])
        all_testing_results = {
            result["instance_id"]: result
            for result in _load_solved_instances(results_directory, "testing")
        }
        missing_exact_results = [
            instance_id
            for instance_id, _ in all_testing_scenarios
            if "exact" not in all_testing_results.get(instance_id, {})
        ]
        retention_instances = [
            {
                "instance_id": instance_id,
                "source": instance.source,
                "sink": instance.sink,
                "exact": all_testing_results[instance_id]["exact"],
                "gat_exact": all_testing_results[instance_id]["gat_exact"],
            }
            for instance_id, instance in all_testing_scenarios
            if (
                "exact" in all_testing_results.get(instance_id, {})
                and "gat_exact" in all_testing_results.get(instance_id, {})
            )
        ]
        if missing_exact_results:
            print(
                "[plot] Skipping exact-route retention plots because exact "
                "solutions are unavailable for: "
                f"{', '.join(missing_exact_results)}",
                flush=True,
            )
        elif retention_instances:
            plot_exact_route_retention_by_threshold(
                retention_instances,
                _importance_thresholds(settings),
                plots_directory / "testing" / "exact_route_retention_testing_instances.png",
                settings["plotting"].get("chord_distance_weighting"),
            )
        gat_instances = [
            {
                "instance_id": instance_id,
                "node_importance": all_testing_results[instance_id][
                    "gat_exact"
                ]["node_importance"],
                "pruning_threshold": all_testing_results[instance_id][
                    "gat_exact"
                ].get("selected_importance_threshold"),
                "exact_route": all_testing_results[instance_id].get(
                    "exact",
                    {},
                ).get("route", []),
            }
            for instance_id, _ in all_testing_scenarios
            if "gat_exact" in all_testing_results.get(instance_id, {})
        ]
        if gat_instances:
            plot_importance_score_distribution(
                gat_instances,
                _importance_thresholds(settings),
                plots_directory / "testing" / "importance_score_distribution.png",
            )
            plot_average_node_importance_by_threshold(
                gat_instances,
                _importance_thresholds(settings),
                plots_directory / "testing" / (
                    "node_importance_by_threshold_testing_instances.png"
                ),
                settings["plotting"].get("chord_distance_weighting"),
            )
        if (
            settings["plotting"].get("individual_analysis_plots", False)
        ):
            thresholds = _importance_thresholds(settings)
            for instance in gat_instances:
                instance_directory = (
                    plots_directory / "testing" / instance["instance_id"]
                )
                plot_importance_score_distribution(
                    [
                        {
                            "instance_id": instance["instance_id"],
                            "node_importance": instance["node_importance"],
                        }
                    ],
                    thresholds,
                    instance_directory / "importance_score_distribution.png",
                )
                plot_node_importance_by_threshold(
                    {
                        "instance_id": instance["instance_id"],
                        "node_importance": instance["node_importance"],
                        "exact_route": instance.get("exact_route", []),
                    },
                    thresholds,
                    instance_directory / (
                        f"node_importance_by_threshold_"
                        f"{instance['instance_id']}.png"
                    ),
                    settings["plotting"].get("chord_distance_weighting"),
                    instance.get("pruning_threshold"),
                )
            if not missing_exact_results:
                for instance in retention_instances:
                    instance_directory = (
                        plots_directory / "testing" / instance["instance_id"]
                    )
                    plot_exact_route_retention_by_threshold(
                        [instance],
                        thresholds,
                        instance_directory / (
                            "exact_route_retention_"
                            f"{instance['instance_id']}.png"
                        ),
                        settings["plotting"].get("chord_distance_weighting"),
                    )


def _run_grasp_analysis_stage(
    settings: dict,
    manifest: dict,
    results_directory: Path,
    plots_directory: Path,
    visited_points_only: bool = False,
    count_only: bool = False,
) -> Path:
    """Run one cumulative GRASP trajectory per instance and plot requested ranks."""
    analysis_settings = settings["grasp_analysis"]
    stage_name = (
        "grasp_count"
        if count_only
        else "grasp_test"
        if visited_points_only
        else "grasp_analysis"
    )
    split_name = analysis_settings["split"]
    iteration_counts = sorted(analysis_settings["iterations"])
    k_values = sorted(analysis_settings["k_values"])
    max_iterations = iteration_counts[-1]
    grasp_settings = _grasp_settings(settings, split_name)
    records = manifest[split_name]
    all_scenarios = _load_scenarios(records)
    scenario_settings = settings["scenario"]
    analysis_selection = analysis_settings.get("selection", {"mode": "all"})
    scenarios = select_scenarios(
        all_scenarios,
        analysis_selection,
        scenario_settings.get("tmax_basis", "endpoint_distance"),
        scenario_settings["map_size"],
    )
    requested_ids = set(analysis_selection.get("instance_ids", []))
    available_ids = {instance_id for instance_id, _ in all_scenarios}
    missing_ids = requested_ids - available_ids
    if missing_ids:
        raise ValueError(
            "grasp_analysis.selection.instance_ids are not present in the "
            f"{split_name} split: {', '.join(sorted(missing_ids))}."
        )
    if not scenarios:
        raise ValueError(
            f"grasp_analysis selection produced no scenarios from the "
            f"{split_name!r} split."
        )
    scenario_paths = {
        record["instance_id"]: record["path"] for record in records
    }
    split_indices = {
        instance_id: index
        for index, (instance_id, _) in enumerate(all_scenarios)
    }
    solved_by_id = {
        solved["instance_id"]: solved
        for solved in _load_solved_instances(results_directory, split_name)
    }
    cache_directory = results_directory / "grasp_iteration_analysis" / split_name
    cache_directory.mkdir(parents=True, exist_ok=True)
    instances = []

    for instance_id, instance in scenarios:
        index = split_indices[instance_id]
        seed = grasp_settings["seed"] + index
        parameters = {
            "instance_file": scenario_paths[instance_id],
            "instance": {
                "vertices": [
                    [node, list(coordinates)]
                    for node, coordinates in instance.vertices.items()
                ],
                "scores": [[node, score] for node, score in instance.scores.items()],
                "source": instance.source,
                "sink": instance.sink,
                "budget": instance.budget,
            },
            "alpha": grasp_settings["alpha"],
            "seed": seed,
        }
        cache_path = cache_directory / f"{instance_id}.json"
        cached = (
            json.loads(cache_path.read_text(encoding="utf-8"))
            if cache_path.exists()
            else None
        )
        if (
            cached is not None
            and cached.get("parameters") == parameters
            and cached.get("completed_iterations", 0) >= max_iterations
        ):
            unique_solutions = cached["unique_solutions"]
            print(
                f"[{stage_name}] Reusing {instance_id} trajectory "
                f"through {cached['completed_iterations']} iterations.",
                flush=True,
            )
        else:
            print(
                f"[{stage_name}] Running {max_iterations} iterations for "
                f"instance {index + 1}/{len(scenarios)}: {instance_id}",
                flush=True,
            )
            grasp_result = run_grasp_with_unique_solutions(
                instance,
                max_iterations,
                grasp_settings["alpha"],
                1,
                seed,
            )
            unique_solutions = grasp_result[-1]
            cache_data = {
                "parameters": parameters,
                "completed_iterations": max_iterations,
                "unique_solutions": unique_solutions,
            }
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_directory,
                prefix=f".{instance_id}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(json.dumps(cache_data, indent=2))
            os.replace(temporary_path, cache_path)

        saved_result = solved_by_id.get(instance_id, {})
        saved_parameters = saved_result.get("solve_parameters", {})
        exact_result = (
            saved_result.get("exact")
            if (
                saved_result.get("instance_file") == scenario_paths[instance_id]
                and saved_parameters.get("instance") == parameters["instance"]
            )
            else None
        )
        instances.append(
            {
                "instance_id": instance_id,
                "unique_solutions": unique_solutions,
                "exact": exact_result,
                "node_count": len(instance.vertices),
            }
        )

    if count_only:
        analysis = build_grasp_solution_count_analysis(
            instances,
            iteration_counts,
            k_values,
        )
        plot_path = plot_grasp_solution_count_analysis(
            analysis,
            plots_directory / "grasp_solution_count" / f"{split_name}.png",
        )
        analysis_path = (
            results_directory
            / "grasp_solution_count"
            / f"{split_name}_analysis.json"
        )
    elif visited_points_only:
        analysis = build_grasp_visited_points_analysis(
            instances,
            iteration_counts,
        )
        plot_path = plot_grasp_visited_points_analysis(
            instances,
            plots_directory / "grasp_visited_points" / f"{split_name}.png",
            iteration_counts,
        )
        analysis_path = (
            results_directory
            / "grasp_visited_points"
            / f"{split_name}_analysis.json"
        )
    else:
        analysis = build_grasp_iteration_analysis(
            instances,
            iteration_counts,
            k_values,
        )
        plot_path = plot_grasp_iteration_analysis(
            analysis,
            plots_directory / "grasp_iteration_analysis" / f"{split_name}.png",
        )
        analysis_path = (
            results_directory
            / "grasp_iteration_analysis"
            / f"{split_name}_analysis.json"
        )
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(
        f"[{stage_name}] Saved plot to {plot_path} and data to {analysis_path}.",
        flush=True,
    )
    return plot_path


def run_experiment(
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    stages: list[str] | None = None,
) -> dict:
    """Kør de angivne trin; spring øvrige trin over og genbrug tidligere artefakter."""
    settings = load_settings(settings_path)
    selected_stages = [
        stage.replace("-", "_")
        for stage in (stages or settings["experiment"]["stages"])
    ]
    if "all" in selected_stages:
        selected_stages = list(DEFAULT_ALL_STAGES)
    _validate_solver_dependencies(settings, selected_stages)
    paths = settings["paths"]
    manifest_path = configured_path(paths["scenario_manifest"])
    dataset_path = configured_path(paths["dataset"])
    model_path = configured_path(paths["model"])
    metadata_path = configured_path(paths["metadata"])
    results_directory = configured_path(paths["results"])
    plots_directory = configured_path(paths["plots"])
    metadata = None
    grasp_analysis_plot = None
    grasp_test_plot = None
    grasp_count_plot = None

    for stage in STAGE_ORDER:
        if stage not in selected_stages:
            continue
        print(f"[{stage}] Starting stage...", flush=True)
        if stage == "scenarios":
            _run_scenario_stage(settings, manifest_path)
        else:
            manifest = _load_scenario_manifest(manifest_path)
            if stage == "solve":
                _run_solve_stage(settings, manifest, results_directory)
            elif stage == "grasp_analysis":
                grasp_analysis_plot = _run_grasp_analysis_stage(
                    settings,
                    manifest,
                    results_directory,
                    plots_directory,
                )
            elif stage == "grasp_test":
                grasp_test_plot = _run_grasp_analysis_stage(
                    settings,
                    manifest,
                    results_directory,
                    plots_directory,
                    visited_points_only=True,
                )
            elif stage == "grasp_count":
                grasp_count_plot = _run_grasp_analysis_stage(
                    settings,
                    manifest,
                    results_directory,
                    plots_directory,
                    count_only=True,
                )
            elif stage == "dataset":
                _run_dataset_stage(
                    settings,
                    manifest,
                    results_directory,
                    dataset_path,
                )
            elif stage == "train":
                metadata = _run_training_stage(
                    settings,
                    dataset_path,
                    model_path,
                    metadata_path,
                )
            elif stage == "evaluate":
                testing_ids = {
                    record["instance_id"] for record in manifest["testing"]
                }
                _persist_evaluation(
                    _load_scenarios(manifest["testing"]),
                    _load_solved_instances(
                        results_directory,
                        "testing",
                        testing_ids,
                    ),
                    settings,
                    model_path,
                    results_directory,
                )
            elif stage == "plot":
                _run_plot_stage(
                    settings,
                    manifest,
                    model_path,
                    results_directory,
                    plots_directory,
                )
        print(f"[{stage}] Stage complete.", flush=True)

    return {
        "stages": selected_stages,
        "scenario_manifest": str(manifest_path),
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "metadata": metadata,
        "results_directory": str(results_directory),
        "plots_directory": str(plots_directory),
        "grasp_analysis_plot": (
            str(grasp_analysis_plot) if grasp_analysis_plot is not None else None
        ),
        "grasp_test_plot": (
            str(grasp_test_plot) if grasp_test_plot is not None else None
        ),
        "grasp_count_plot": (
            str(grasp_count_plot) if grasp_count_plot is not None else None
        ),
    }


def main() -> None:
    """Kør alle konfigurerede trin eller overskriv dem med gentagne --stage valg."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument(
        "--stage",
        choices=(*STAGE_ORDER, "grasp-count", "all"),
        action="append",
        help="Kør kun dette trin; kan angives flere gange.",
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            run_experiment(arguments.settings, arguments.stage),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
