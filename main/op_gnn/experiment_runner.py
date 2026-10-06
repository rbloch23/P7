"""Afvikl hele scenarie-, løsnings-, trænings- og evalueringsforløbet."""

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


def _scenario_sets(settings: dict) -> tuple[list, list]:
    """Skab eller indlæs begge scenariesæt og anvend de valgte delmængder."""
    # Én tilstand bestemmer, om scenarier kommer fra generatoren eller fra disk.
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


def _solve_scenarios(
    scenarios: list,
    split_name: str,
    settings: dict,
    results_directory: Path,
) -> list[dict]:
    """Kør begge eksisterende løsnere og gem hvert instansresultat separat."""
    # Der gemmes én JSON-fil per instans, så enkelte kørsler kan genfindes.
    split_directory = results_directory / split_name
    split_directory.mkdir(parents=True, exist_ok=True)
    grasp_settings = settings["grasp"]
    solved_instances = []

    # Begge solveres mål gemmes på samme identifikator for direkte sammenligning.
    for index, (instance_id, instance) in enumerate(scenarios):
        # Instansnavnet kopieres ind i Exact-resultatet, så det kan læses alene.
        exact_result = solve_instance_exact(instance)
        exact_result["instance"] = instance_id
        solved = {
            "instance_id": instance_id,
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


def _persist_evaluation(
    scenarios: list,
    solved_instances: list[dict],
    settings: dict,
    model_path: Path,
    results_directory: Path,
) -> list[dict]:
    """Prun hvert testsæt, sammenlign de valgte metoder og gem resultatmål."""
    # Instansopslag undgår at serialisere objektet sammen med løseresultater.
    scenario_by_id = dict(scenarios)
    evaluation_methods = settings["solver_selection"]["evaluation"]
    gat_settings = settings["gat"]
    pruning_settings = settings["pruning"]
    comparison = []

    # Exact er reference; de øvrige metoder tilføjes kun efter indstillingsvalget.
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


def _plot_selected(
    split_name: str,
    scenarios: list,
    solved_instances: list[dict],
    settings: dict,
    plots_directory: Path,
) -> None:
    """Tegn kun de konfigurerede instanser i trænings- eller testsættet."""
    # Plotmodulet indlæses først, når visualisering er slået til.
    from main.op_gnn.plotting import plot_solutions

    plot_settings = settings["plotting"]
    selected_ids = set(plot_settings["instance_ids"])
    # Eksplicitte navne har forrang; ellers begrænses udvalget til de første N.
    if selected_ids:
        selected_scenarios = [
            scenario for scenario in scenarios if scenario[0] in selected_ids
        ]
    else:
        selected_scenarios = scenarios[: plot_settings["first_n"]]
    solved_by_id = {item["instance_id"]: item for item in solved_instances}
    for instance_id, instance in selected_scenarios:
        plot_solutions(
            instance_id,
            instance,
            solved_by_id[instance_id],
            plots_directory / split_name,
        )


def run_experiment(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> dict:
    """Orkestrér samtlige pipeline-trin ud fra én settings-fil."""
    # Læs stier og parametre én gang, så alle trin følger samme konfiguration.
    settings = load_settings(settings_path)
    paths = settings["paths"]
    dataset_path = configured_path(paths["dataset"])
    model_path = configured_path(paths["model"])
    metadata_path = configured_path(paths["metadata"])
    results_directory = configured_path(paths["results"])
    plots_directory = configured_path(paths["plots"])

    # Først klargøres og løses begge datasæt med de eksisterende algoritmer.
    training_scenarios, testing_scenarios = _scenario_sets(settings)
    training_results = _solve_scenarios(
        training_scenarios,
        "training",
        settings,
        results_directory,
    )
    testing_results = _solve_scenarios(
        testing_scenarios,
        "testing",
        settings,
        results_directory,
    )

    # Kun det konfigurerede træningsudvalg bliver konverteret til GAT-eksempler.
    training_subset = select_scenarios(
        training_scenarios,
        settings["training_subset"],
    )
    selected_ids = [instance_id for instance_id, _ in training_subset]
    selected_id_set = set(selected_ids)
    training_instance_by_id = dict(training_scenarios)
    selected_solutions = [
        {
            **solved,
            "instance_object": training_instance_by_id[solved["instance_id"]],
        }
        for solved in training_results
        if solved["instance_id"] in selected_id_set
    ]
    training_source = settings["solver_selection"]["training_source"]
    examples = create_training_dataset(
        selected_solutions,
        training_source,
        settings["grasp"]["k"],
        settings["scenario"]["map_size"],
    )
    # Datasæt, vægte og metadata skrives til hver sin konfigurerede placering.
    metadata = train_gat(
        examples,
        settings["gat"],
        training_source,
        settings["grasp"]["k"],
        selected_ids,
        dataset_path,
        model_path,
        metadata_path,
    )

    # Testmålingerne inkluderer GAT-pruning, når metoden er valgt i settings.
    _persist_evaluation(
        testing_scenarios,
        testing_results,
        settings,
        model_path,
        results_directory,
    )

    # Figurer fremstilles efter evalueringen, så alle valgte ruter er tilgængelige.
    if settings["plotting"]["enabled"]:
        plot_split = settings["plotting"]["split"]
        if plot_split in {"training", "both"}:
            plot_ids = settings["plotting"]["instance_ids"]
            if plot_ids:
                training_plot_scenarios = [
                    scenario
                    for scenario in training_scenarios
                    if scenario[0] in plot_ids
                ]
            else:
                training_plot_scenarios = training_scenarios[
                    : settings["plotting"]["first_n"]
                ]
            training_plot_ids = {
                instance_id for instance_id, _ in training_plot_scenarios
            }
            training_plot_results = [
                dict(item)
                for item in training_results
                if item["instance_id"] in training_plot_ids
            ]
            for solved in training_plot_results:
                instance = training_instance_by_id[solved["instance_id"]]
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
                (results_directory / "training" / f"{solved['instance_id']}.json").write_text(
                    json.dumps(solved, indent=2),
                    encoding="utf-8",
                )
            _plot_selected(
                "training",
                training_plot_scenarios,
                training_plot_results,
                settings,
                plots_directory,
            )
        if plot_split in {"testing", "both"}:
            _plot_selected(
                "testing",
                testing_scenarios,
                testing_results,
                settings,
                plots_directory,
            )

    return {
        "training_instance_count": len(training_scenarios),
        "testing_instance_count": len(testing_scenarios),
        "training_example_count": len(examples),
        "model_path": str(model_path),
        "metadata": metadata,
        "comparison_path": str(results_directory / "comparison.json"),
    }


def main() -> None:
    """Gør det muligt at starte et eksperiment med en alternativ settings-fil."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    arguments = parser.parse_args()
    print(json.dumps(run_experiment(arguments.settings), indent=2))


if __name__ == "__main__":
    main()
