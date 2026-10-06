"""Kør valgte eksperimentstrin og genbrug artefakter fra tidligere trin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from main.op_gnn.configuration import (
    DEFAULT_SETTINGS_PATH,
    configured_path,
    load_settings,
)
from main.op_gnn.dataset_creation import create_training_dataset
from main.op_gnn.evaluation import add_percentage_gaps, evaluate_gat_exact
from main.op_gnn.gat_training import train_gat
from main.op_gnn.scenario_generation import generate_scenarios
from main.op_gnn.scenario_loading import (
    load_scenarios,
    select_scenarios,
    split_scenario_files,
)
from main.op_gnn.solvers.exact import solve_instance_exact
from main.op_gnn.solvers.grasp import solve_instance_grasp
from main.setup.load_instance import Instance


STAGE_ORDER = ("scenarios", "solve", "dataset", "train", "evaluate", "plot")


def _scenario_sets(settings: dict) -> tuple[list, list]:
    """Generér eller indlæs scenarier og anvend de konfigurerede datasætudvalg."""
    scenario_settings = settings["scenario"]
    if scenario_settings["mode"] == "generate":
        training_files = generate_scenarios(
            configured_path(scenario_settings["training_directory"]),
            scenario_settings["training_count"],
            scenario_settings["node_count"],
            scenario_settings["tmax_ratio"],
            scenario_settings["map_size"],
            scenario_settings["seed"],
            "train",
        )
        testing_files = generate_scenarios(
            configured_path(scenario_settings["testing_directory"]),
            scenario_settings["testing_count"],
            scenario_settings["node_count"],
            scenario_settings["tmax_ratio"],
            scenario_settings["map_size"],
            scenario_settings["seed"] + scenario_settings["training_count"],
            "test",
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
    )
    testing = select_scenarios(
        load_scenarios(testing_files),
        scenario_settings["testing_selection"],
    )
    return training, testing


def _run_scenario_stage(settings: dict, manifest_path: Path) -> None:
    """Klargør scenarie-filer én gang og gem den faste train/test-opdeling."""
    training, testing = _scenario_sets(settings)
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
    grasp_settings = settings["grasp"]
    solved_instances = []

    for index, (instance_id, instance) in enumerate(scenarios):
        exact_result = solve_instance_exact(instance)
        exact_result["instance"] = instance_id
        solved = {
            "instance_id": instance_id,
            "instance_file": scenario_paths[instance_id],
            "exact": exact_result,
            "grasp": solve_instance_grasp(
                instance,
                iterations=grasp_settings["iterations"],
                alpha=grasp_settings["alpha"],
                k=grasp_settings["k"],
                seed=grasp_settings["seed"] + index,
            ),
        }
        solved_instances.append(solved)
        (split_directory / f"{instance_id}.json").write_text(
            json.dumps(solved, indent=2),
            encoding="utf-8",
        )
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
    """Kør Exact og GRASP på de gemte trænings- og testsituationer."""
    for split_name in ("training", "testing"):
        records = manifest[split_name]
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
    training_scenarios = _load_scenarios(manifest["training"])
    training_subset = select_scenarios(
        training_scenarios,
        settings["training_subset"],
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
    examples = create_training_dataset(
        selected_solutions,
        settings["solver_selection"]["training_source"],
        settings["grasp"]["k"],
        settings["scenario"]["map_size"],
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
    selected_ids = sorted({example["instance_id"] for example in examples})
    return train_gat(
        examples,
        settings["gat"],
        settings["solver_selection"]["training_source"],
        settings["grasp"]["k"],
        selected_ids,
        dataset_path,
        model_path,
        metadata_path,
    )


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
    comparison = []

    for solved in solved_instances:
        instance_id = solved["instance_id"]
        results = {"exact": solved["exact"]}
        if "grasp" in evaluation_methods:
            results["grasp"] = solved["grasp"]
        if "gat_exact" in evaluation_methods:
            results["gat_exact"] = evaluate_gat_exact(
                scenario_by_id[instance_id],
                str(model_path),
                gat_settings["hidden_channels"],
                pruning_settings["relevance_threshold"],
                settings["scenario"]["map_size"],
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
    (results_directory / "comparison.json").write_text(
        json.dumps(comparison, indent=2),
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
    else:
        scenarios = scenarios[: plot_settings["first_n"]]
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
        for instance_id, instance in scenarios:
            solved = next(
                result for result in solved_instances
                if result["instance_id"] == instance_id
            )
            if split_name == "training":
                solved["gat_exact"] = evaluate_gat_exact(
                    instance,
                    str(model_path),
                    settings["gat"]["hidden_channels"],
                    settings["pruning"]["relevance_threshold"],
                    settings["scenario"]["map_size"],
                )
                add_percentage_gaps(
                    {
                        "exact": solved["exact"],
                        "grasp": solved["grasp"],
                        "gat_exact": solved["gat_exact"],
                    }
                )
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


def run_experiment(
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    stages: list[str] | None = None,
) -> dict:
    """Kør de angivne trin; spring øvrige trin over og genbrug tidligere artefakter."""
    settings = load_settings(settings_path)
    selected_stages = stages or settings["experiment"]["stages"]
    if "all" in selected_stages:
        selected_stages = list(STAGE_ORDER)
    paths = settings["paths"]
    manifest_path = configured_path(paths["scenario_manifest"])
    dataset_path = configured_path(paths["dataset"])
    model_path = configured_path(paths["model"])
    metadata_path = configured_path(paths["metadata"])
    results_directory = configured_path(paths["results"])
    plots_directory = configured_path(paths["plots"])
    metadata = None

    for stage in STAGE_ORDER:
        if stage not in selected_stages:
            continue
        if stage == "scenarios":
            _run_scenario_stage(settings, manifest_path)
        else:
            manifest = _load_scenario_manifest(manifest_path)
            if stage == "solve":
                _run_solve_stage(settings, manifest, results_directory)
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

    return {
        "stages": selected_stages,
        "scenario_manifest": str(manifest_path),
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "metadata": metadata,
        "results_directory": str(results_directory),
        "plots_directory": str(plots_directory),
    }


def main() -> None:
    """Kør alle konfigurerede trin eller overskriv dem med gentagne --stage valg."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument(
        "--stage",
        choices=(*STAGE_ORDER, "all"),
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
