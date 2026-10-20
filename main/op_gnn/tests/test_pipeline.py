"""Afprøv de nye hjælpefunktioner uden at starte et helt Gurobi-eksperiment."""

import json
import tempfile
import unittest
from pathlib import Path

from main.op_gnn.dataset_creation import graph_representation
from main.op_gnn.experiment_runner import run_experiment
from main.op_gnn.gat_training import train_gat
from main.op_gnn.scenario_generation import generate_scenarios
from main.op_gnn.scenario_loading import (
    load_scenarios,
    select_scenarios,
    split_scenario_files,
)
from main.op_gnn.solvers.grasp import solve_instance_grasp
from main.op_gnn.vertex_pruning import predict_relevance, prune_vertices
from main.setup.grasp_solver import run_grasp, run_grasp_with_runtime
from main.setup.load_instance import Instance


class ExperimentPipelineTests(unittest.TestCase):
    """Kontrollér centrale dataformater og bagudkompatibel GRASP-adfærd."""

    def test_scenario_generation_and_loading_round_trip(self) -> None:
        """Generatorens fil kan indlæses og overholder det valgte budgetforhold."""
        # Testens midlertidige fil placeres i testmappen og fjernes automatisk.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            generated = generate_scenarios(
                temporary_directory,
                count=1,
                node_count=4,
                tmax_ratio=2.0,
                map_size=100.0,
                seed=7,
                prefix="test",
            )
            loaded = load_scenarios(generated)
            instance_id, instance = loaded[0]
            source_x, source_y = instance.vertices[instance.source]
            sink_x, sink_y = instance.vertices[instance.sink]
            endpoint_distance = (
                (source_x - sink_x) ** 2 + (source_y - sink_y) ** 2
            ) ** 0.5

            self.assertEqual(instance_id, "test_0001")
            self.assertEqual(len(instance.vertices), 4)
            self.assertAlmostEqual(instance.budget, 2.0 * endpoint_distance, delta=0.02)

    def test_graph_contains_complete_edges_and_solver_labels(self) -> None:
        """Hver rettet nodekant findes, og rutevalgte noder får positive labels."""
        # En lille kendt instans gør nodeorden og kanter lette at kontrollere.
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
            scores={1: 0.0, 2: 5.0, 3: 0.0},
            source=1,
            sink=3,
            budget=2.0,
        )

        graph = graph_representation(instance, [1, 2, 3], map_size=2.0)

        self.assertEqual(len(graph["edges"]), 9)
        self.assertEqual(graph["labels"], [1.0, 1.0, 1.0])
        self.assertEqual(graph["feature_names"][-2:], ["is_source", "is_sink"])

    def test_scenario_subset_selects_explicit_ids(self) -> None:
        """Navngiven udvalgstilstand begrænser kun til de ønskede scenarier."""
        # Tomme instanser er her blot identitetsbærere for udvalgshjælperen.
        scenarios = [
            ("first", Instance({}, {}, 0, 0, 0.0)),
            ("second", Instance({}, {}, 0, 0, 0.0)),
        ]

        selected = select_scenarios(
            scenarios,
            {"mode": "ids", "instance_ids": ["second"], "count": 0},
        )

        self.assertEqual([instance_id for instance_id, _ in selected], ["second"])

    def test_existing_scenarios_support_configured_random_split(self) -> None:
        """Eksisterende tekstinstanser deles i disjunkte train- og testmængder."""
        # Generér filer først, så testen kun afprøver den eksisterende filindlæsningsvej.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            input_directory = Path(temporary_directory) / "input"
            generate_scenarios(
                input_directory,
                count=5,
                node_count=4,
                tmax_ratio=2.0,
                map_size=100.0,
                seed=8,
                prefix="existing",
            )
            training_files, testing_files = split_scenario_files(
                input_directory,
                input_directory,
                input_directory,
                split_method="random",
                train_ratio=0.6,
                seed=5,
            )

        self.assertEqual((len(training_files), len(testing_files)), (3, 2))
        self.assertFalse(set(training_files) & set(testing_files))

    def test_grasp_runtime_extension_preserves_legacy_result_shape(self) -> None:
        """Eksisterende kald får fire værdier, mens pipeline kan bede om runtime."""
        # Den direkte solver-API testes både med og uden den nye runtime-udvidelse.
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 1.0), 3: (2.0, 0.0)},
            scores={1: 0.0, 2: 5.0, 3: 0.0},
            source=1,
            sink=3,
            budget=4.0,
        )

        legacy_result = run_grasp(instance, 2, 0.2, 2, seed=3)
        detailed_result = run_grasp_with_runtime(instance, 2, 0.2, 2, seed=3)
        adapter_result = solve_instance_grasp(instance, 2, 0.2, 2, 3)

        self.assertEqual(len(legacy_result), 4)
        self.assertEqual(len(detailed_result), 5)
        self.assertEqual(adapter_result["route"], [1, 2, 3])
        self.assertGreaterEqual(adapter_result["runtime"], 0.0)

    def test_gat_training_checkpoint_and_vertex_pruning(self) -> None:
        """Træn modellen, genindlæs vægte og fjern lavest scorede knuder."""
        # En minimal graf holder træningstesten hurtig, men dækker lagring og inference.
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 1.0), 3: (2.0, 0.0)},
            scores={1: 0.0, 2: 5.0, 3: 0.0},
            source=1,
            sink=3,
            budget=4.0,
        )
        graph = graph_representation(instance, [1, 2, 3], map_size=2.0)
        example = {
            "instance_id": "tiny",
            "solution_rank": 1,
            "source_score": 5.0,
            **graph,
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            output_directory = Path(temporary_directory)
            model_path = output_directory / "model.pt"
            train_gat(
                [example],
                {
                    "hidden_channels": 4,
                    "epochs": 1,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "dropout": 0.0,
                    "negative_slope": 0.2,
                    "seed": 3,
                },
                "exact",
                1,
                ["tiny"],
                output_directory / "dataset.json",
                model_path,
                output_directory / "metadata.json",
            )
            gat_settings = {
                "hidden_channels": 4,
                "dropout": 0.0,
                "negative_slope": 0.2,
            }
            probabilities = predict_relevance(
                instance,
                str(model_path),
                gat_settings,
                2.0,
            )
            reduced_instance, removed_nodes = prune_vertices(
                instance,
                {1: 0.0, 2: 0.0, 3: 0.0},
                k_percentage=34,
            )

        self.assertEqual(set(probabilities), {1, 2, 3})
        self.assertEqual(set(reduced_instance.vertices), {1, 3})
        self.assertEqual(removed_nodes, {2})

    def test_vertex_pruning_removes_percentage_of_lowest_probabilities(self) -> None:
        """Fjern procentdel af alle knuder med lavest score, uden at fjerne endepunkter."""
        instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (1.0, 0.0),
                3: (2.0, 0.0),
                4: (3.0, 0.0),
                5: (4.0, 0.0),
            },
            scores={1: 0.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 0.0},
            source=1,
            sink=5,
            budget=4.0,
        )

        reduced_instance, removed_nodes = prune_vertices(
            instance,
            {1: 0.0, 2: 0.8, 3: 0.1, 4: 0.4, 5: 0.0},
            k_percentage=40,
        )

        self.assertEqual(removed_nodes, {3, 4})
        self.assertEqual(set(reduced_instance.vertices), {1, 2, 5})

    def test_pipeline_stages_resume_from_saved_artifacts(self) -> None:
        """Kør hvert trin i sin egen proceskontekst med gemte mellemresultater."""
        # Små scenarier og én epoke gør alle uafhængige trin hurtige at afprøve.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            output_directory = Path(temporary_directory)
            settings = {
                "experiment": {"stages": ["all"]},
                "scenario": {
                    "mode": "generate",
                    "node_count": 3,
                    "tmax_ratio": 100.0,
                    "map_size": 10.0,
                    "training_count": 1,
                    "testing_count": 1,
                    "training_directory": str(output_directory / "scenarios/train"),
                    "testing_directory": str(output_directory / "scenarios/test"),
                    "input_directory": str(output_directory / "scenarios"),
                    "split_method": "random",
                    "train_ratio": 0.8,
                    "seed": 11,
                    "training_selection": {
                        "mode": "all",
                        "count": 0,
                        "instance_ids": [],
                    },
                    "testing_selection": {
                        "mode": "all",
                        "count": 0,
                        "instance_ids": [],
                    },
                },
                "solver_selection": {
                    "training_source": "k_best_grasp",
                    "evaluation": ["exact", "grasp", "gat_exact"],
                },
                "grasp": {
                    "iterations": 2,
                    "alpha": 0.2,
                    "seed": 11,
                    "k": 2,
                },
                "gat": {
                    "hidden_channels": 4,
                    "epochs": 1,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "dropout": 0.0,
                    "negative_slope": 0.2,

                    "seed": 11,
                },
                "training_subset": {
                    "mode": "all",
                    "count": 0,
                    "instance_ids": [],
                },
                "pruning": {"k": 1, "relevance_threshold": 0.0},

                "plotting": {
                    "enabled": True,
                    "split": "testing",
                    "instance_ids": [],
                    "first_n": 1,
                },
                "paths": {
                    "scenario_manifest": str(output_directory / "manifest.json"),
                    "dataset": str(output_directory / "dataset.json"),
                    "model": str(output_directory / "model.pt"),
                    "metadata": str(output_directory / "metadata.json"),
                    "results": str(output_directory / "results"),
                    "plots": str(output_directory / "plots"),
                },
            }
            settings_path = output_directory / "settings.json"
            settings_path.write_text(json.dumps(settings), encoding="utf-8")

            run_experiment(settings_path, ["scenarios"])
            self.assertTrue(Path(settings["paths"]["scenario_manifest"]).exists())
            self.assertFalse(Path(settings["paths"]["results"]).exists())
            run_experiment(settings_path, ["solve"])
            run_experiment(settings_path, ["dataset"])
            self.assertTrue(Path(settings["paths"]["dataset"]).exists())
            run_experiment(settings_path, ["train"])
            self.assertTrue(Path(settings["paths"]["model"]).exists())
            run_experiment(settings_path, ["evaluate"])
            comparison_path = Path(settings["paths"]["results"]) / "comparison.json"
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(comparison[0]["methods"]),
                {"exact", "grasp", "gat_exact"},
            )
            run_experiment(settings_path, ["plot"])
            self.assertEqual(
                len(list(Path(settings["paths"]["plots"]).glob("**/*.png"))),
                4,
            )


if __name__ == "__main__":
    unittest.main()
