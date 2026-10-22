"""Afprøv de nye hjælpefunktioner uden at starte et helt Gurobi-eksperiment."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main.op_gnn.dataset_creation import create_training_dataset, graph_representation
from main.op_gnn.evaluation import (
    add_percentage_gaps,
    evaluate_gat_exact,
    summarize_comparison,
)
from main.op_gnn.experiment_runner import (
    _persist_evaluation,
    _solve_scenarios,
    _run_training_stage,
    run_experiment,
)
from main.op_gnn.grasp_iteration_analysis import build_grasp_iteration_analysis
from main.op_gnn.gat_training import train_gat
from main.op_gnn.scenario_generation import (
    generate_scenario_groups,
    generate_scenarios,
)
from main.op_gnn.scenario_loading import (
    load_scenarios,
    select_scenarios,
    split_scenario_files,
)
from main.op_gnn.solvers.grasp import solve_instance_grasp
from main.setup.exact_solver import _find_selected_cycles, solve_exact
from main.op_gnn.vertex_pruning import (
    load_gat_model,
    predict_relevance,
    prune_vertices,
)
from main.setup.grasp_solver import run_grasp, run_grasp_with_runtime
from main.setup.load_instance import Instance


class ExperimentPipelineTests(unittest.TestCase):
    """Kontrollér centrale dataformater og bagudkompatibel GRASP-adfærd."""

    def test_zero_exact_score_produces_zero_percentage_gaps(self) -> None:
        """Et nul som reference-score giver nul procentgab for alle metoder."""
        results = {
            "exact": {"score": 0},
            "grasp": {"score": 0},
            "gat_exact": {"score": 0},
        }

        add_percentage_gaps(results)

        self.assertEqual(
            [result["gap_percent"] for result in results.values()],
            [0.0, 0.0, 0.0],
        )

    def test_k_best_grasp_dataset_aggregates_routes_per_instance(self) -> None:
        """Multiple GRASP routes become one graph with node-selection frequencies."""
        instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (1.0, 0.0),
                3: (1.0, 1.0),
                4: (2.0, 0.0),
            },
            scores={1: 0.0, 2: 5.0, 3: 6.0, 4: 0.0},
            source=1,
            sink=4,
            budget=3.0,
        )
        larger_instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (1.0, 0.0),
                3: (1.0, 1.0),
                4: (2.0, 0.0),
                5: (2.0, 1.0),
                6: (3.0, 0.0),
            },
            scores={1: 0.0, 2: 5.0, 3: 7.0, 4: 10.0, 5: 4.0, 6: 0.0},
            source=1,
            sink=6,
            budget=5.0,
        )
        examples = create_training_dataset(
            [
                {
                    "instance_id": "scenario",
                    "instance_object": instance,
                    "grasp": {
                        "best_solutions": [
                            {"score": 5.0, "route": [1, 2, 4]},
                            {"score": 55.0, "route": [1, 3, 4]},
                        ]
                    },
                },
                {
                    "instance_id": "larger_scenario",
                    "instance_object": larger_instance,
                    "grasp": {
                        "best_solutions": [
                            {"score": 10.0, "route": [1, 4, 6]}
                        ]
                    },
                },
            ],
            "k_best_grasp",
            k=2,
            map_size=2.0,
            tau=50.0,
        )

        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["solution_count"], 2)
        self.assertEqual(examples[0]["source_scores"], [5.0, 55.0])
        self.assertEqual(examples[0]["tau"], 50.0)
        self.assertEqual(examples[0]["max_node_count"], 6)
        self.assertAlmostEqual(examples[0]["features"][1][2], 5.0 / 6.0)
        self.assertAlmostEqual(examples[0]["features"][2][2], 1.0)
        self.assertAlmostEqual(examples[0]["features"][0][9], 4.0 / 6.0)
        self.assertAlmostEqual(examples[1]["features"][0][9], 1.0)
        lower_score_weight = math.exp(-1) / (1 + math.exp(-1))
        higher_score_weight = 1 / (1 + math.exp(-1))
        self.assertAlmostEqual(
            examples[0]["solution_weights"][0],
            lower_score_weight,
        )
        self.assertAlmostEqual(
            examples[0]["solution_weights"][1],
            higher_score_weight,
        )
        self.assertEqual(examples[0]["labels"][0], 1.0)
        self.assertAlmostEqual(examples[0]["labels"][1], examples[0]["solution_weights"][0])
        self.assertAlmostEqual(examples[0]["labels"][2], examples[0]["solution_weights"][1])
        self.assertEqual(examples[0]["labels"][3], 1.0)

        sharper_examples = create_training_dataset(
            [
                {
                    "instance_id": "scenario",
                    "instance_object": instance,
                    "grasp": {
                        "best_solutions": [
                            {"score": 5.0, "route": [1, 2, 4]},
                            {"score": 55.0, "route": [1, 3, 4]},
                        ]
                    },
                }
            ],
            "k_best_grasp",
            k=2,
            map_size=2.0,
            tau=10.0,
        )
        self.assertEqual(sharper_examples[0]["tau"], 10.0)
        self.assertGreater(
            sharper_examples[0]["solution_weights"][1],
            examples[0]["solution_weights"][1],
        )

    def test_training_dataset_cleanup_setting_only_removes_after_success(self) -> None:
        """Dataset retention follows the setting and keeps data if training fails."""
        examples = [{"instance_id": "scenario"}]
        settings = {
            "gat": {},
            "solver_selection": {"training_source": "k_best_grasp"},
            "grasp": {"k": 2},
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            directory = Path(temp_dir)
            dataset_path = directory / "dataset.json"
            dataset_path.write_text(json.dumps(examples), encoding="utf-8")
            with patch(
                "main.op_gnn.experiment_runner.train_gat",
                return_value={"trained": True},
            ) as train_mock:
                metadata = _run_training_stage(
                    {**settings, "keep_training_dataset": True},
                    dataset_path,
                    directory / "model.pt",
                    directory / "metadata.json",
                )
            self.assertTrue(dataset_path.exists())
            self.assertEqual(metadata, {"trained": True})
            train_mock.assert_called_once()

            with patch(
                "main.op_gnn.experiment_runner.train_gat",
                return_value={"trained": True},
            ):
                _run_training_stage(
                    {**settings, "keep_training_dataset": False},
                    dataset_path,
                    directory / "model.pt",
                    directory / "metadata.json",
                )
            self.assertFalse(dataset_path.exists())

            dataset_path.write_text(json.dumps(examples), encoding="utf-8")
            with patch(
                "main.op_gnn.experiment_runner.train_gat",
                side_effect=RuntimeError("training failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "training failed"):
                    _run_training_stage(
                        {**settings, "keep_training_dataset": False},
                        dataset_path,
                        directory / "model.pt",
                        directory / "metadata.json",
                    )
            self.assertTrue(dataset_path.exists())

    def test_grasp_is_gap_reference_when_exact_is_not_evaluated(self) -> None:
        """GRASP and GAT+Exact can be compared without a full Exact result."""
        results = {
            "grasp": {"score": 80.0},
            "gat_exact": {"score": 100.0},
        }

        add_percentage_gaps(results)

        self.assertEqual(results["grasp"]["gap_percent"], 0.0)
        self.assertEqual(results["gat_exact"]["gap_percent"], -25.0)

    def test_evaluation_persists_grasp_and_gat_without_exact_baseline(self) -> None:
        """Evaluation output and summaries work with GRASP as the reference."""
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 0.0)},
            scores={1: 0.0, 2: 0.0},
            source=1,
            sink=2,
            budget=1.0,
        )
        grasp_result = {
            "score": 80.0,
            "route": [1, 2],
            "length": 1.0,
            "remaining_budget": 0.0,
            "runtime": 0.02,
        }
        gat_result = {
            "score": 100.0,
            "route": [1, 2],
            "length": 1.0,
            "remaining_budget": 0.0,
            "runtime": 0.01,
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            results_directory = Path(temp_dir)
            (results_directory / "testing").mkdir()
            with patch(
                "main.op_gnn.experiment_runner.load_gat_model",
                return_value=object(),
            ) as load_model, patch(
                "main.op_gnn.experiment_runner.evaluate_gat_exact",
                return_value=gat_result,
            ) as evaluate_gat:
                comparison = _persist_evaluation(
                    [("test_one", instance)],
                    [{"instance_id": "test_one", "grasp": grasp_result}],
                    {
                        "solver_selection": {
                            "evaluation": ["grasp", "gat_exact"]
                        },
                        "gat": {},
                        "pruning": {"k": 30},
                        "scenario": {"map_size": 100.0},
                    },
                    Path("model.pt"),
                    results_directory,
                )
            load_model.assert_called_once_with("model.pt", {})
            evaluate_gat.assert_called_once()

            saved_comparison = json.loads(
                (results_directory / "comparison.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(saved_comparison["gap_reference"], "grasp")
        methods = comparison[0]["methods"]
        self.assertEqual(set(methods), {"grasp", "gat_exact"})
        self.assertEqual(methods["grasp"]["gap_percent"], 0.0)
        self.assertEqual(methods["gat_exact"]["gap_percent"], -25.0)
        self.assertEqual(
            saved_comparison["summary"]["methods"]["gat_exact"][
                "mean_speedup_vs_grasp"
            ],
            2.0,
        )
        self.assertEqual(
            saved_comparison["summary"]["methods"]["gat_exact"][
                "grasp_match_rate"
            ],
            0.0,
        )

    def test_gat_exact_runtime_starts_after_model_is_loaded(self) -> None:
        """Per-instance timing excludes model loading performed by its caller."""
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 0.0)},
            scores={1: 0.0, 2: 0.0},
            source=1,
            sink=2,
            budget=1.0,
        )
        model = object()
        exact_result = {
            "score": 0.0,
            "route": [1, 2],
            "length": 1.0,
            "remaining_budget": 0.0,
            "runtime": 0.5,
        }
        with patch(
            "main.op_gnn.evaluation.perf_counter",
            side_effect=[10.0, 14.0],
        ), patch(
            "main.op_gnn.evaluation.predict_relevance",
            return_value={1: 1.0, 2: 1.0},
        ) as predict, patch(
            "main.op_gnn.evaluation.solve_instance_exact",
            return_value=exact_result,
        ):
            result = evaluate_gat_exact(
                instance,
                model,
                pruning_k_percentage=0,
                map_size=100.0,
            )

        self.assertEqual(result["runtime"], 4.0)
        predict.assert_called_once_with(instance, model, 100.0)

    def test_comparison_summary_aggregates_test_instances(self) -> None:
        """Sammenfat kvalitet, runtime og speedup på tværs af testinstanser."""
        summary = summarize_comparison(
            [
                {
                    "instance_id": "one",
                    "methods": {
                        "exact": {
                            "runtime": 4.0,
                            "objective_score": 100.0,
                            "remaining_budget": 1.0,
                            "gap_percent": 0.0,
                        },
                        "gat_exact": {
                            "runtime": 2.0,
                            "objective_score": 90.0,
                            "remaining_budget": 2.0,
                            "gap_percent": 10.0,
                        },
                    },
                },
                {
                    "instance_id": "two",
                    "methods": {
                        "exact": {
                            "runtime": 6.0,
                            "objective_score": 200.0,
                            "remaining_budget": 1.0,
                            "gap_percent": 0.0,
                        },
                        "gat_exact": {
                            "runtime": 1.0,
                            "objective_score": 200.0,
                            "remaining_budget": 1.0,
                            "gap_percent": 0.0,
                        },
                    },
                },
            ]
        )

        gat_summary = summary["methods"]["gat_exact"]
        self.assertEqual(summary["instance_count"], 2)
        self.assertEqual(gat_summary["instance_count"], 2)
        self.assertEqual(gat_summary["mean_gap_percent"], 5.0)
        self.assertEqual(gat_summary["mean_runtime_seconds"], 1.5)
        self.assertEqual(gat_summary["mean_speedup_vs_exact"], 4.0)
        self.assertEqual(gat_summary["exact_match_rate"], 0.5)

    def test_solve_stage_reuses_completed_scenarios(self) -> None:
        """Et tidligere gemt resultat genbruges, mens manglende instanser løses."""
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 0.0)},
            scores={1: 0.0, 2: 0.0},
            source=1,
            sink=2,
            budget=1.0,
        )
        result_fields = {
            "score": 0.0,
            "route": [1, 2],
            "length": 1.0,
            "remaining_budget": 0.0,
            "runtime": 0.01,
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            results_directory = Path(temp_dir)
            training_directory = results_directory / "training"
            training_directory.mkdir()
            cached_result = {
                "instance_id": "cached",
                "instance_file": "cached.txt",
                "solve_parameters": {
                    "solvers": ["exact", "grasp"],
                    "exact_solver": {"subtour_constraints": "lazy_sec"},
                    "instance": {
                        "vertices": [[1, [0.0, 0.0]], [2, [1.0, 0.0]]],
                        "scores": [[1, 0.0], [2, 0.0]],
                        "source": 1,
                        "sink": 2,
                        "budget": 1.0,
                    },
                    "grasp": {
                        "iterations": 10,
                        "alpha": 0.2,
                        "k": 1,
                        "seed": 42,
                        "runtime_measurement": "total_run",
                    },
                },
                "exact": result_fields,
                "grasp": {**result_fields, "best_solutions": []},
            }
            (training_directory / "cached.json").write_text(
                json.dumps(cached_result),
                encoding="utf-8",
            )
            scenarios = [("cached", instance), ("pending", instance)]
            records = [
                {"instance_id": instance_id, "path": f"{instance_id}.txt"}
                for instance_id, _ in scenarios
            ]

            with patch(
                "main.op_gnn.experiment_runner.solve_instance_exact",
                return_value=dict(result_fields),
            ) as exact_solver, patch(
                "main.op_gnn.experiment_runner.solve_instance_grasp",
                return_value={
                    **result_fields,
                    "best_solutions": [{"score": 0.0, "route": [1, 2]}],
                },
            ) as grasp_solver:
                solved = _solve_scenarios(
                    scenarios,
                    records,
                    "training",
                    {
                        "solver_selection": {
                            "solve": {
                                "training": ["exact", "grasp"],
                                "testing": ["exact", "grasp"],
                            }
                        },
                        "grasp": {
                            "iterations": 10,
                            "alpha": 0.2,
                            "k": 1,
                            "seed": 42,
                        }
                    },
                    results_directory,
                )

            self.assertEqual(
                [result["instance_id"] for result in solved],
                ["cached", "pending"],
            )
            exact_solver.assert_called_once()
            grasp_solver.assert_called_once()
            self.assertTrue((training_directory / "pending.json").exists())

    def test_solver_selection_can_differ_between_splits(self) -> None:
        """Training and testing can each select Exact, GRASP, or both."""
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 0.0)},
            scores={1: 0.0, 2: 0.0},
            source=1,
            sink=2,
            budget=1.0,
        )
        solver_settings = {
            "solver_selection": {
                "solve": {
                    "training": ["exact"],
                    "testing": ["grasp"],
                }
            },
            "grasp": {
                "iterations": 10,
                "alpha": 0.2,
                "k": 1,
                "seed": 42,
            },
        }
        result_fields = {
            "score": 0.0,
            "route": [1, 2],
            "length": 1.0,
            "remaining_budget": 0.0,
            "runtime": 0.01,
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            results_directory = Path(temp_dir)
            with patch(
                "main.op_gnn.experiment_runner.solve_instance_exact",
                return_value=dict(result_fields),
            ) as exact_solver, patch(
                "main.op_gnn.experiment_runner.solve_instance_grasp",
                return_value={
                    **result_fields,
                    "best_solutions": [{"score": 0.0, "route": [1, 2]}],
                },
            ) as grasp_solver:
                training_result = _solve_scenarios(
                    [("train_one", instance)],
                    [{"instance_id": "train_one", "path": "train_one.txt"}],
                    "training",
                    solver_settings,
                    results_directory,
                )[0]
                testing_result = _solve_scenarios(
                    [("test_one", instance)],
                    [{"instance_id": "test_one", "path": "test_one.txt"}],
                    "testing",
                    solver_settings,
                    results_directory,
                )[0]

        self.assertIn("exact", training_result)
        self.assertNotIn("grasp", training_result)
        self.assertNotIn("exact", testing_result)
        self.assertIn("grasp", testing_result)
        exact_solver.assert_called_once()
        grasp_solver.assert_called_once()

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

            self.assertEqual(
                instance_id,
                "test_basis_endpoint_distance_tmax_2_0001",
            )
            self.assertEqual(len(instance.vertices), 4)
            self.assertAlmostEqual(instance.budget, 2.0 * endpoint_distance, delta=0.02)

    def test_scenario_generation_can_scale_tmax_by_map_size(self) -> None:
        """Budget uses the configured map side when that tmax basis is selected."""
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            generated = generate_scenarios(
                temporary_directory,
                count=1,
                node_count=4,
                tmax_ratio=2.0,
                map_size=10.0,
                seed=7,
                prefix="map_size",
                tmax_basis="map_size",
            )
            endpoint_generated = generate_scenarios(
                temporary_directory,
                count=1,
                node_count=4,
                tmax_ratio=2.0,
                map_size=10.0,
                seed=7,
                prefix="map_size",
                tmax_basis="endpoint_distance",
            )
            _, instance = load_scenarios(generated)[0]
            _, endpoint_instance = load_scenarios(endpoint_generated)[0]

        self.assertNotEqual(generated[0].name, endpoint_generated[0].name)
        self.assertIn("_basis_map_size_tmax_2_", generated[0].stem)
        self.assertAlmostEqual(instance.budget, 20.0, delta=0.02)
        self.assertNotAlmostEqual(endpoint_instance.budget, instance.budget)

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
        self.assertEqual(len(graph["edge_features"]), 9)
        self.assertEqual(len(graph["features"][0]), 10)
        self.assertEqual(graph["labels"], [1.0, 1.0, 1.0])
        self.assertEqual(
            graph["feature_names"][3:5],
            ["is_source", "is_sink"],
        )

    def test_scenario_subset_selects_node_count_and_tmax_criteria(self) -> None:
        """Kriterieudvalg matcher både instansens størrelse og budgetforhold."""
        scenarios = [
            (
                "n3_t2",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    4.0,
                ),
            ),
            (
                "n4_t3",
                Instance(
                    {
                        1: (0.0, 0.0),
                        2: (1.0, 0.0),
                        3: (2.0, 0.0),
                        4: (3.0, 0.0),
                    },
                    {1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0},
                    4,
                    1,
                    9.0,
                ),
            ),
        ]

        selected = select_scenarios(
            scenarios,
            {
                "mode": "criteria",
                "node_counts": [4],
                "tmax_ratios": [3.0],
            },
        )

        self.assertEqual([instance_id for instance_id, _ in selected], ["n4_t3"])

    def test_scenario_subset_uses_map_size_tmax_basis(self) -> None:
        """Criteria selection interprets tmax ratios against map_size when set."""
        scenarios = [
            (
                "map_ratio",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    20.0,
                ),
            ),
            (
                "endpoint_ratio",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    4.0,
                ),
            ),
        ]

        selected = select_scenarios(
            scenarios,
            {"mode": "criteria", "tmax_ratios": [2.0]},
            tmax_basis="map_size",
            map_size=10.0,
        )

        self.assertEqual([instance_id for instance_id, _ in selected], ["map_ratio"])

    def test_scenario_selection_filters_ratio_basis_by_filename(self) -> None:
        """The basis marker lets filters distinguish generated file types."""
        scenarios = [
            (
                "train_basis_endpoint_distance_tmax_2_0001",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    4.0,
                ),
            ),
            (
                "train_basis_map_size_tmax_2_0001",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    20.0,
                ),
            ),
        ]

        selected = select_scenarios(
            scenarios,
            {
                "mode": "criteria",
                "tmax_basis": "map_size",
                "tmax_ratios": [2.0],
            },
            tmax_basis="endpoint_distance",
            map_size=10.0,
        )

        self.assertEqual(
            [instance_id for instance_id, _ in selected],
            ["train_basis_map_size_tmax_2_0001"],
        )

    def test_scenario_selection_can_filter_by_instance_id_and_node_count(self) -> None:
        """Detailed scenario filters are combined within a split."""
        scenarios = [
            (
                "selected",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    2.0,
                ),
            ),
            (
                "same_size_not_selected",
                Instance(
                    {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                    {1: 0.0, 2: 1.0, 3: 0.0},
                    3,
                    1,
                    2.0,
                ),
            ),
            (
                "different_size",
                Instance(
                    {
                        1: (0.0, 0.0),
                        2: (1.0, 0.0),
                        3: (2.0, 0.0),
                        4: (3.0, 0.0),
                    },
                    {1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0},
                    4,
                    1,
                    3.0,
                ),
            ),
        ]

        selected = select_scenarios(
            scenarios,
            {
                "mode": "criteria",
                "instance_ids": ["selected", "different_size"],
                "node_counts": [3],
            },
        )

        self.assertEqual([instance_id for instance_id, _ in selected], ["selected"])

    def test_scenario_generation_creates_each_node_count_and_tmax_group(self) -> None:
        """Generér én gruppe for hver kombination af n og tmax."""
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            generated = generate_scenario_groups(
                temporary_directory,
                count=1,
                node_counts=[3, 4],
                tmax_ratios=[2.0, 3.0],
                map_size=10.0,
                seed=7,
                prefix="train",
            )
            loaded = load_scenarios(generated)

        self.assertEqual(len(loaded), 4)
        self.assertEqual(
            {len(instance.vertices) for _, instance in loaded},
            {3, 4},
        )
        self.assertEqual(
            {path.stem.rsplit("_tmax_", 1)[1].split("_")[0] for path in generated},
            {"2", "3"},
        )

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

    def test_grasp_top_k_contains_only_unique_routes(self) -> None:
        """Repeated candidate routes are stored once in the top-K results."""
        instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (1.0, 0.0),
                3: (1.0, 1.0),
                4: (2.0, 0.0),
            },
            scores={1: 0.0, 2: 5.0, 3: 6.0, 4: 0.0},
            source=1,
            sink=4,
            budget=4.0,
        )
        candidate_routes = [
            [1, 2, 4],
            [1, 3, 4],
            [1, 2, 4],
            [1, 3, 4],
        ]
        with patch(
            "main.setup.grasp_solver._construct",
            side_effect=candidate_routes,
        ), patch(
            "main.setup.grasp_solver._local_search",
            side_effect=lambda route, _: route,
        ):
            _, _, _, best_routes = run_grasp(
                instance,
                iterations=len(candidate_routes),
                alpha=0.2,
                k=4,
                seed=1,
            )

        route_keys = [tuple(route) for _, route in best_routes]
        self.assertEqual(len(route_keys), len(set(route_keys)))
        self.assertEqual(set(route_keys), {(1, 2, 4), (1, 3, 4)})

    def test_exact_solver_accepts_mtz_and_lazy_sec(self) -> None:
        """Both configured subtour methods solve the same small instance."""
        instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (1.0, 0.0),
                3: (1.0, 1.0),
                4: (2.0, 0.0),
            },
            scores={1: 0.0, 2: 5.0, 3: 6.0, 4: 0.0},
            source=1,
            sink=4,
            budget=4.0,
        )

        mtz_result = solve_exact(instance, "mtz")
        lazy_sec_result = solve_exact(instance, "lazy_sec")

        self.assertEqual(mtz_result["score"], lazy_sec_result["score"])
        self.assertTrue(mtz_result["optimal"])
        self.assertTrue(lazy_sec_result["optimal"])
        self.assertEqual(
            _find_selected_cycles(
                [1, 2, 3, 4],
                {1: 4, 2: 3, 3: 2},
            ),
            [[2, 3]],
        )

    def test_lazy_sec_rejects_profitable_disconnected_cycle(self) -> None:
        """Lazy SEC cuts prevent collecting prizes from a disconnected cycle."""
        instance = Instance(
            vertices={
                1: (0.0, 0.0),
                2: (5.0, 50.0),
                3: (6.0, 50.0),
                4: (5.5, 50.866),
                5: (10.0, 0.0),
            },
            scores={1: 0.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 0.0},
            source=1,
            sink=5,
            budget=14.0,
        )

        result = solve_exact(instance, "lazy_sec")

        self.assertEqual(result["route"], [1, 5])
        self.assertEqual(result["score"], 0.0)
        self.assertTrue(result["optimal"])

    def test_exact_solver_rejects_unknown_subtour_method(self) -> None:
        """Invalid constraint settings fail before model construction."""
        instance = Instance({}, {}, source=1, sink=1, budget=0.0)

        with self.assertRaisesRegex(ValueError, "mtz.*lazy_sec"):
            solve_exact(instance, "unknown")

    def test_grasp_runtime_covers_all_iterations(self) -> None:
        """The detailed GRASP API measures elapsed time across the entire run."""
        instance = Instance(
            vertices={1: (0.0, 0.0), 2: (1.0, 1.0), 3: (2.0, 0.0)},
            scores={1: 0.0, 2: 5.0, 3: 0.0},
            source=1,
            sink=3,
            budget=4.0,
        )

        with patch(
            "main.setup.grasp_solver.perf_counter",
            side_effect=[10.0, 13.5],
        ):
            result = run_grasp_with_runtime(
                instance,
                iterations=2,
                alpha=0.2,
                k=2,
                seed=3,
            )

        self.assertEqual(result[4], 3.5)

    def test_grasp_iteration_analysis_tracks_kth_unique_solution_quality(self) -> None:
        """Rank quality improves cumulatively and prefers Exact as its reference."""
        analysis = build_grasp_iteration_analysis(
            [
                {
                    "instance_id": "exact_instance",
                    "exact": {"score": 100.0},
                    "unique_solutions": [
                        {"iteration": 1, "score": 80.0, "route": [1, 2, 4]},
                        {"iteration": 2, "score": 40.0, "route": [1, 3, 4]},
                        {"iteration": 4, "score": 70.0, "route": [1, 2, 3, 4]},
                    ],
                },
                {
                    "instance_id": "grasp_reference_instance",
                    "unique_solutions": [
                        {"iteration": 1, "score": 40.0, "route": [1, 3, 4]},
                        {"iteration": 2, "score": 30.0, "route": [1, 2, 4]},
                        {"iteration": 4, "score": 50.0, "route": [1, 2, 3, 4]},
                    ],
                },
                {
                    "instance_id": "late_second_solution",
                    "exact": {"score": 100.0},
                    "unique_solutions": [
                        {"iteration": 1, "score": 80.0, "route": [1, 2, 4]},
                        {"iteration": 4, "score": 60.0, "route": [1, 3, 4]},
                    ],
                },
            ],
            iteration_counts=[2, 4],
            k_values=[1, 2],
        )

        self.assertEqual(
            [row["reference_method"] for row in analysis["instances"]],
            ["exact", "grasp", "exact"],
        )
        rank_two_values = [
            row["mean_1_minus_gap_percent"]
            for row in analysis["series"]
            if row["k"] == 2
        ]
        self.assertAlmostEqual(rank_two_values[0], 100.0 / 3)
        self.assertEqual(rank_two_values[1], 70.0)

    def test_grasp_analysis_stage_runs_once_and_reuses_ordered_trajectory(self) -> None:
        """The stage runs through the largest iteration count once, independent of k."""
        unique_solutions = [
            {"iteration": 1, "score": 8.0, "route": [1, 2, 4]},
            {"iteration": 2, "score": 4.0, "route": [1, 3, 4]},
            {"iteration": 4, "score": 6.0, "route": [1, 2, 3, 4]},
        ]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            directory = Path(temp_dir)
            instance_path = directory / "instance.txt"
            instance_path.write_text(
                "3\n0 0 0\n1 0 8\n2 0 4\n3 0 0\n",
                encoding="utf-8",
            )
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "training": [],
                        "testing": [
                            {
                                "instance_id": "case",
                                "path": str(instance_path),
                            },
                            {
                                "instance_id": "other_case",
                                "path": str(instance_path),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            results_directory = directory / "results"
            testing_results = results_directory / "testing"
            testing_results.mkdir(parents=True)
            (testing_results / "case.json").write_text(
                json.dumps(
                    {
                        "instance_id": "case",
                        "instance_file": str(instance_path),
                        "solve_parameters": {
                            "instance": {
                                "vertices": [
                                    [1, [0.0, 0.0]],
                                    [2, [1.0, 0.0]],
                                    [3, [2.0, 0.0]],
                                    [4, [3.0, 0.0]],
                                ],
                                "scores": [
                                    [1, 0.0],
                                    [2, 8.0],
                                    [3, 4.0],
                                    [4, 0.0],
                                ],
                                "source": 1,
                                "sink": 4,
                                "budget": 3.0,
                            }
                        },
                        "exact": {"score": 10.0},
                    }
                ),
                encoding="utf-8",
            )
            settings_path = directory / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "experiment": {"stages": ["grasp_analysis"]},
                        "solver_selection": {},
                        "grasp": {"alpha": 0.2, "seed": 7},
                        "grasp_analysis": {
                            "iterations": [2, 4],
                            "k_values": [1, 2],
                            "split": "testing",
                            "selection": {
                                "mode": "criteria",
                                "instance_ids": ["case"],
                            },
                        },
                        "scenario": {
                            "map_size": 10.0,
                            "tmax_basis": "endpoint_distance",
                        },
                        "plotting": {"split": "testing"},
                        "paths": {
                            "scenario_manifest": str(manifest_path),
                            "dataset": str(directory / "dataset.json"),
                            "model": str(directory / "model.pt"),
                            "metadata": str(directory / "metadata.json"),
                            "results": str(results_directory),
                            "plots": str(directory / "plots"),
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "main.op_gnn.experiment_runner.run_grasp_with_unique_solutions",
                return_value=(
                    [1, 2, 4],
                    8.0,
                    [],
                    [],
                    0.01,
                    unique_solutions,
                ),
            ) as grasp_runner:
                first_result = run_experiment(
                    settings_path,
                    ["grasp_analysis"],
                )
                second_result = run_experiment(
                    settings_path,
                    ["grasp_analysis"],
                )

            grasp_runner.assert_called_once()
            self.assertEqual(grasp_runner.call_args.args[1], 4)
            self.assertEqual(grasp_runner.call_args.args[3], 1)
            self.assertEqual(
                first_result["grasp_analysis_plot"],
                second_result["grasp_analysis_plot"],
            )
            self.assertTrue(Path(first_result["grasp_analysis_plot"]).exists())
            data = json.loads(
                (
                    results_directory
                    / "grasp_iteration_analysis"
                    / "testing_analysis.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                [
                    row["mean_1_minus_gap_percent"]
                    for row in data["series"]
                    if row["k"] == 2
                ],
                [40.0, 60.0],
            )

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
        graph = graph_representation(
            instance,
            [1, 2, 3],
            map_size=2.0,
            max_node_count=6,
        )
        example = {
            "instance_id": "tiny",
            "solution_rank": 1,
            "source_score": 5.0,
            "max_node_count": 6,
            **graph,
        }
        second_example = {
            **example,
            "instance_id": "tiny_validation",
        }

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary_directory:
            output_directory = Path(temporary_directory)
            model_path = output_directory / "model.pt"
            train_gat(
                [example, second_example],
                {
                    "hidden_channels": 4,
                    "epochs": 5,
                    "patience": 1,
                    "min_delta": 1000.0,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "dropout": 0.0,
                    "negative_slope": 0.2,
                    "seed": 3,
                },
                "exact",
                1,
                ["tiny", "tiny_validation"],
                output_directory / "dataset.json",
                model_path,
                output_directory / "metadata.json",
            )
            metadata = json.loads(
                (output_directory / "metadata.json").read_text(encoding="utf-8")
            )
            gat_settings = {
                "hidden_channels": 4,
                "dropout": 0.0,
                "negative_slope": 0.2,
            }
            gat_model = load_gat_model(str(model_path), gat_settings)
            probabilities = predict_relevance(instance, gat_model, 2.0)
            reduced_instance, removed_nodes = prune_vertices(
                instance,
                {1: 0.0, 2: 0.0, 3: 0.0},
                k_percentage=34,
            )

        self.assertEqual(set(probabilities), {1, 2, 3})
        self.assertEqual(gat_model.max_node_count, 6)
        self.assertEqual(metadata["max_node_count"], 6)
        self.assertEqual(metadata["epochs_trained"], 2)
        self.assertEqual(metadata["best_epoch"], 1)
        self.assertEqual(len(metadata["validation_losses"]), 2)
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
                    "node_counts": [3],
                    "tmax_ratios": [100.0],
                    "map_size": 10.0,
                    "training_count": 2,
                    "testing_count": 1,
                    "training_directory": str(output_directory / "scenarios/train"),
                    "testing_directory": str(output_directory / "scenarios/test"),
                    "input_directory": str(output_directory / "scenarios"),
                    "split_method": "random",
                    "train_ratio": 0.8,
                    "seed": 11,
                    "training_selection": {"mode": "all"},
                    "testing_selection": {"mode": "all"},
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
                    "epochs": 2,
                    "patience": 20,
                    "min_delta": 0.0001,
                    "validation_fraction": 0.2,
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "dropout": 0.0,
                    "negative_slope": 0.2,

                    "seed": 11,
                },
                "training_subset": {
                    "mode": "all"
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
                set(comparison["instances"][0]["methods"]),
                {"exact", "grasp", "gat_exact"},
            )
            self.assertEqual(comparison["summary"]["instance_count"], 1)
            run_experiment(settings_path, ["plot"])
            self.assertEqual(
                len(list(Path(settings["paths"]["plots"]).glob("**/*.png"))),
                4,
            )


if __name__ == "__main__":
    unittest.main()
