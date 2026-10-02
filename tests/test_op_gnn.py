"""Focused tests for the OP GNN input, inference model, and pruning helpers."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
import matplotlib.pyplot as plt
from torch_geometric.data import Batch
from torch_geometric.data.data import BaseData

import exact_solver
from op_gnn import compare_pruned as comparison_module
from op_gnn import run_experiment as experiment_module
from op_gnn.data import OrienteeringDataset, build_graph, load_labeled_instances
from op_gnn.config import TrainConfig
from op_gnn.compare_pruned import _gap_percent
from op_gnn.model import ModelConfig, OrienteeringGAT
from op_gnn.predict import predict_instance
from op_gnn.pruning import prune_instance
from op_gnn.train import train_model
from plotting import _draw_nodes
from problem import Instance, load_instance


def make_instance() -> Instance:
    return Instance(
        vertices={1: (0.0, 0.0), 2: (3.0, 0.0), 3: (0.0, 4.0), 4: (3.0, 4.0)},
        scores={1: 0.0, 2: 5.0, 3: 7.0, 4: 0.0},
        source=1,
        sink=4,
        budget=10.0,
    )


def make_fixed_predictor(probabilities: dict[int, float]) -> SimpleNamespace:
    def predict(instance: Instance) -> SimpleNamespace:
        return SimpleNamespace(
            probabilities={
                node_id: probabilities[node_id] for node_id in instance.vertices
            }
        )

    return SimpleNamespace(predict=predict)


class OrienteeringGNNTests(unittest.TestCase):
    def test_percent_gap_uses_maximization_reference(self) -> None:
        gap = _gap_percent(100.0, 85.0)
        if gap is None:
            self.fail("A non-zero reference should produce a defined percentage gap")
        self.assertAlmostEqual(gap, 15.0)
        self.assertEqual(_gap_percent(0.0, 0.0), 0.0)
        self.assertIsNone(_gap_percent(0.0, 1.0))

    def test_experiment_runner_generates_instances_from_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_test_directory = root / "downloaded_tests"
            source_test_directory.mkdir()
            source_test_file = source_test_directory / "benchmark.txt"
            source_test_file.write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(root / "output"),
                            "test_instance_mode": "published",
                            "test_instances_dir": str(source_test_directory),
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                            "train_count": 3,
                            "seed": 7,
                            "map_size": 100,
                        },
                        "solving": {
                            "use_exact": False,
                            "grasp_iterations": 2,
                        },
                        "training": {
                            "label_source": "grasp",
                            "train_fraction": 0.5,
                            "validation_fraction": 0.25,
                            "test_fraction": 0.25,
                        },
                    }
                ),
                encoding="utf-8",
            )

            def fake_grasp(instance: Instance, **kwargs: object) -> tuple[list[int], float]:
                self.assertEqual(kwargs["iterations"], 2)
                self.assertIsInstance(kwargs["seed"], int)
                return [instance.source, instance.sink], 0.0

            with (
                patch.object(
                    exact_solver,
                    "solve_exact",
                    side_effect=AssertionError("Exact solver must be disabled"),
                ),
                patch.object(
                    experiment_module,
                    "grasp_orienteering",
                    side_effect=fake_grasp,
                ),
                patch.object(
                    experiment_module,
                    "train_model",
                    return_value={"test_metrics": {}},
                ) as train_model_mock,
            ):
                summary = experiment_module.run_experiment(
                    settings_path, action="generate"
                )
            category_paths = summary["categories"]
            self.assertIsInstance(category_paths, list)
            if not isinstance(category_paths, list) or not category_paths:
                self.fail("Experiment summary should contain generated categories")
            self.assertIsInstance(category_paths[0], str)
            if not isinstance(category_paths[0], str):
                self.fail("Category paths should be strings")
            category_directory = Path(category_paths[0])
            training_manifest = json.loads(
                (category_directory / "training_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                training_manifest["instances"],
                [
                    {"instance": "train_0001.txt"},
                    {"instance": "train_0002.txt"},
                    {"instance": "train_0003.txt"},
                ],
            )
            first_instance_path = category_directory / "train_0001.txt"
            original_instance = first_instance_path.read_text(encoding="utf-8")
            dataset_metadata_path = category_directory / "dataset.json"
            dataset_metadata = json.loads(
                dataset_metadata_path.read_text(encoding="utf-8")
            )
            dataset_metadata["seed"] += 1_000_000
            dataset_metadata_path.write_text(
                json.dumps(dataset_metadata), encoding="utf-8"
            )
            experiment_module.run_experiment(settings_path, action="generate")
            self.assertEqual(
                first_instance_path.read_text(encoding="utf-8"), original_instance
            )
            first_instance_path.write_text("stale partial output\n", encoding="utf-8")
            (category_directory / "training_manifest.json").unlink()
            dataset_metadata_path.unlink()
            resumed_summary = experiment_module.run_experiment(
                settings_path, action="generate"
            )
            self.assertEqual(resumed_summary["categories"], [str(category_directory)])
            self.assertEqual(
                first_instance_path.read_text(encoding="utf-8"), original_instance
            )
            training_manifest = json.loads(
                (category_directory / "training_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            test_directory = root / "output" / "instances" / "testing" / "nodes_4"
            testing_manifest = json.loads(
                (test_directory / "testing_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(len(training_manifest["instances"]), 3)
            self.assertEqual(train_model_mock.call_count, 0)
            with (
                patch.object(
                    exact_solver,
                    "solve_exact",
                    side_effect=AssertionError("Exact solver must be disabled"),
                ),
                patch.object(
                    experiment_module,
                    "grasp_orienteering",
                    side_effect=fake_grasp,
                ),
                patch.object(
                    experiment_module,
                    "train_model",
                    return_value={"test_metrics": {}},
                ) as train_model_mock,
            ):
                experiment_module.run_experiment(settings_path, action="solve")
                training_manifest = json.loads(
                    (category_directory / "training_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                testing_manifest = json.loads(
                    (test_directory / "testing_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertTrue(
                    all(
                        "grasp_solution" in item
                        and "exact_solution" not in item
                        for item in training_manifest["instances"]
                    )
                )
                self.assertTrue(
                    all(
                        "grasp_solution" in item
                        for item in testing_manifest["instances"]
                    )
                )
                experiment_module.run_experiment(settings_path, action="generate")
                testing_manifest = json.loads(
                    (test_directory / "testing_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertTrue(
                    all(
                        "grasp_solution" in item
                        for item in testing_manifest["instances"]
                    )
                )
                experiment_module.run_experiment(settings_path, action="train")
            self.assertEqual(len(testing_manifest["instances"]), 1)
            indexed_test_file = test_directory / "benchmark.txt"
            if indexed_test_file.is_symlink():
                self.assertEqual(indexed_test_file.resolve(), source_test_file.resolve())
            else:
                self.assertEqual(
                    indexed_test_file.read_bytes(), source_test_file.read_bytes()
                )
            self.assertEqual(train_model_mock.call_count, 2)
            first_training_example = load_labeled_instances(
                category_directory / "training_manifest.json", label_source="grasp"
            )[0]
            self.assertEqual(first_training_example.label_source, "grasp")
            self.assertEqual(len(first_training_example.instance.vertices), 4)
            endpoint_distance = math.dist(
                first_training_example.instance.vertices[1],
                first_training_example.instance.vertices[4],
            )
            self.assertAlmostEqual(
                first_training_example.instance.budget / endpoint_distance,
                2,
                places=3,
            )
            self.assertIn(
                "instances/training/tmax_2/nodes_4",
                str(category_directory).replace("\\", "/"),
            )
            category_checkpoint = train_model_mock.call_args_list[0].kwargs[
                "checkpoint_path"
            ]
            global_checkpoint = train_model_mock.call_args_list[1].kwargs[
                "checkpoint_path"
            ]
            self.assertEqual(
                Path(category_checkpoint).parent.name,
                "model",
            )
            self.assertEqual(
                Path(global_checkpoint).parent.name,
                "all_sizes",
            )

    def test_solve_stage_persists_exact_and_grasp_routes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "output"
            category_dir = (
                output_dir / "instances" / "training" / "tmax_2" / "nodes_4"
            )
            category_dir.mkdir(parents=True)
            instance_path = category_dir / "train_0001.txt"
            instance_path.write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            (category_dir / "dataset.json").write_text(
                json.dumps({"seed": 11, "node_count": 4, "tmax": 2}), encoding="utf-8"
            )
            manifest_path = category_dir / "training_manifest.json"
            manifest_path.write_text(
                json.dumps({"instances": [{"instance": instance_path.name}]}),
                encoding="utf-8",
            )
            test_directory = output_dir / "instances" / "testing" / "nodes_4"
            test_directory.mkdir(parents=True)
            (test_directory / "test_0001.txt").write_text(
                instance_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            test_manifest_path = test_directory / "testing_manifest.json"
            test_manifest_path.write_text(
                json.dumps({"instances": [{"instance": "test_0001.txt"}]}),
                encoding="utf-8",
            )
            settings = {
                "generation": {
                    "output_dir": str(output_dir),
                    "test_instance_mode": "published",
                    "seed": 11,
                },
                "solving": {"use_exact": True, "grasp_iterations": 3},
            }

            with (
                patch.object(
                    exact_solver,
                    "solve_exact",
                    return_value={
                        "route": [1, 4],
                        "score": 0.0,
                        "length": 5.0,
                        "objective": 0.0,
                        "optimal": True,
                        "mip_gap": 0.0,
                        "instance": None,
                    },
                ),
                patch.object(
                    experiment_module,
                    "grasp_orienteering",
                    return_value=([1, 2, 4], 5.0),
                ),
            ):
                counts = experiment_module.solve_datasets(settings, [category_dir])

            records = json.loads(manifest_path.read_text(encoding="utf-8"))["instances"]
            test_records = json.loads(
                test_manifest_path.read_text(encoding="utf-8")
            )["instances"]
            self.assertEqual(counts, {"exact": 2, "grasp": 2})
            self.assertEqual(records[0]["exact_solution"]["route"], [1, 4])
            self.assertEqual(records[0]["grasp_solution"]["route"], [1, 2, 4])
            self.assertEqual(test_records[0]["exact_solution"]["route"], [1, 4])
            self.assertEqual(test_records[0]["grasp_solution"]["route"], [1, 2, 4])
            for record in (records[0], test_records[0]):
                for solution_key in ("exact_solution", "grasp_solution"):
                    self.assertGreaterEqual(
                        record[solution_key]["runtime_seconds"], 0.0
                    )

    def test_comparison_reuses_cached_full_instance_grasp_solution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            test_directory = output_dir / "instances" / "testing" / "nodes_4"
            test_directory.mkdir(parents=True)
            (test_directory / "test_0001.txt").write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            (test_directory / "testing_manifest.json").write_text(
                json.dumps(
                    {
                        "instances": [
                            {
                                "instance": "test_0001.txt",
                                "grasp_solution": {
                                    "route": [1, 2, 4],
                                    "score": 5.0,
                                    "runtime_seconds": 1.25,
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 2,
                            "use_exact": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(
                        {1: 0.9, 2: 0.8, 3: 0.2, 4: 0.9}
                    ),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    return_value=([1, 2, 4], 5.0),
                ) as grasp_mock,
            ):
                rows = comparison_module.compare_pruned_solutions(settings_path)

            grasp_mock.assert_called_once()
            full_grasp = next(row for row in rows if row["method"] == "grasp_full")
            self.assertEqual(full_grasp["objective"], 5.0)
            self.assertEqual(full_grasp["runtime_seconds"], 1.25)

    def test_comparison_writes_solver_runtimes_and_optimality_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            test_directory = output_dir / "instances" / "testing" / "nodes_4"
            test_directory.mkdir(parents=True)
            instance_file = test_directory / "test_0001.txt"
            instance_file.write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            (test_directory / "testing_manifest.json").write_text(
                json.dumps(
                    {"instances": [{"instance": "test_0001.txt", "seed": 10}]}
                ),
                encoding="utf-8",
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 2,
                            "use_exact": True,
                            "generate_plots": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            probabilities = {1: 0.9, 2: 0.2, 3: 0.8, 4: 0.9}

            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(probabilities),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[
                        ([1, 2, 4], 5.0),
                        ([1, 3, 4], 7.0),
                    ],
                ),
                patch.object(
                    exact_solver,
                    "solve_exact",
                    side_effect=[
                        {"route": [1, 3, 4], "objective": 7.0, "optimal": True},
                        {"route": [1, 3, 4], "objective": 7.0, "optimal": True},
                    ],
                ),
            ):
                rows = comparison_module.compare_pruned_solutions(
                    settings_path, selector="tmax=2,n=4"
                )

            self.assertEqual(len(rows), 4)
            first_gap = rows[0]["gap_percent"]
            if first_gap is None:
                self.fail("The optimal reference should yield a percentage gap")
            self.assertAlmostEqual(first_gap, 100 * (7 - 5) / 7)
            self.assertEqual(rows[-1]["gap_percent"], 0.0)
            self.assertTrue((output_dir / "comparison.csv").exists())
            self.assertTrue((output_dir / "comparison_summary.json").exists())
            plot_directory = (
                output_dir / "plots" / "tmax_2_nodes_4" / "nodes_4" / "test_0001"
            )
            for filename in (
                "instance.png",
                "grasp.png",
                "exact.png",
                "gnn_grasp.png",
                "gnn_exact.png",
            ):
                self.assertTrue((plot_directory / filename).exists())

    def test_generated_test_instances_use_tmax_and_size_categories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(root / "output"),
                            "test_instance_mode": "generated",
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                            "train_count": 3,
                            "test_count": 2,
                            "seed": 9,
                            "map_size": 20,
                        },
                        "training": {
                            "label_source": "grasp",
                            "train_fraction": 0.5,
                            "validation_fraction": 0.25,
                            "test_fraction": 0.25,
                        },
                    }
                ),
                encoding="utf-8",
            )

            experiment_module.run_experiment(settings_path, action="generate")
            test_dir = (
                root
                / "output"
                / "instances"
                / "testing"
                / "tmax_2"
                / "nodes_4"
            )
            manifest = json.loads(
                (test_dir / "testing_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                comparison_module._test_manifests(root / "output", "generated"),
                [(4, test_dir / "testing_manifest.json")],
            )
            self.assertEqual(
                comparison_module._test_manifests(root / "output", "published"), []
            )
            self.assertEqual(len(manifest["instances"]), 2)
            self.assertTrue((test_dir / "test_0001.txt").exists())
            self.assertTrue((test_dir / "test_0002.txt").exists())
            for record in manifest["instances"]:
                instance = load_instance(test_dir / record["instance"])
                direct_distance = math.dist(
                    instance.vertices[instance.source],
                    instance.vertices[instance.sink],
                )
                self.assertAlmostEqual(instance.budget / direct_distance, 2, places=3)

    def test_comparison_can_skip_all_per_instance_plots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            test_dir = output_dir / "instances" / "testing" / "nodes_4"
            test_dir.mkdir(parents=True)
            (test_dir / "benchmark.txt").write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            (test_dir / "testing_manifest.json").write_text(
                json.dumps({"instances": [{"instance": "benchmark.txt"}]}),
                encoding="utf-8",
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 1,
                            "use_exact": False,
                            "generate_plots": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(
                        {1: 0.9, 2: 0.2, 3: 0.8, 4: 0.9}
                    ),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[([1, 2, 4], 5.0), ([1, 3, 4], 7.0)],
                ),
                patch.object(comparison_module, "plot_all_solutions") as plot_mock,
            ):
                rows = comparison_module.compare_pruned_solutions(settings_path)
            self.assertEqual(len(rows), 2)
            plot_mock.assert_not_called()

    def test_grasp_only_comparison_skips_exact_solver(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            test_directory = output_dir / "instances" / "testing" / "nodes_4"
            test_directory.mkdir(parents=True)
            (test_directory / "test_0001.txt").write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            (test_directory / "testing_manifest.json").write_text(
                json.dumps(
                    {"instances": [{"instance": "test_0001.txt", "seed": 10}]}
                ),
                encoding="utf-8",
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 2,
                            "use_exact": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            probabilities = {1: 0.9, 2: 0.2, 3: 0.8, 4: 0.9}
            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(probabilities),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[([1, 2, 4], 5.0), ([1, 3, 4], 7.0)],
                ),
                patch.object(
                    exact_solver,
                    "solve_exact",
                    side_effect=AssertionError("Exact solver must be disabled"),
                ),
            ):
                rows = comparison_module.compare_pruned_solutions(
                    settings_path, selector="tmax=2,n=4"
                )

            self.assertEqual([row["method"] for row in rows], [
                "grasp_full",
                "gnn_top_50_grasp",
            ])
            self.assertTrue(all(row["gap_reference"] == "full_grasp" for row in rows))
            self.assertIsNone(rows[0]["reference_exact_optimal"])
            grasp_relative_gap = rows[1]["gap_percent"]
            if grasp_relative_gap is None:
                self.fail("GRASP reference should produce a relative score difference")
            self.assertAlmostEqual(grasp_relative_gap, -40.0)

    def test_all_size_model_compares_every_indexed_test_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            for node_count in (4, 5):
                test_directory = (
                    output_dir / "instances" / "testing" / f"nodes_{node_count}"
                )
                test_directory.mkdir(parents=True)
                node_lines = [
                    "0 0 0",
                    "3 0 5",
                    "0 4 7",
                    "3 4 0",
                ]
                if node_count == 5:
                    node_lines.insert(3, "1 2 6")
                (test_directory / "benchmark.txt").write_text(
                    "15 1\n" + "\n".join(node_lines) + "\n",
                    encoding="utf-8",
                )
                (test_directory / "testing_manifest.json").write_text(
                    json.dumps(
                        {"instances": [{"instance": "benchmark.txt"}]}
                    ),
                    encoding="utf-8",
                )

            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 2,
                            "use_exact": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            def predict(instance: Instance) -> SimpleNamespace:
                probabilities = {
                    node: 0.9
                    for node in instance.vertices
                }
                return SimpleNamespace(probabilities=probabilities)

            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=SimpleNamespace(predict=predict),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[
                        ([1, 4], 5.0),
                        ([1, 4], 5.0),
                        ([1, 5], 5.0),
                        ([1, 5], 5.0),
                    ],
                ),
            ):
                rows = comparison_module.compare_pruned_solutions(
                    settings_path, selector="all"
                )

            self.assertEqual({row["node_count"] for row in rows}, {4, 5})
            self.assertTrue(all(row["model_selector"] == "all" for row in rows))
            self.assertTrue(all(row["tmax"] is None for row in rows))

    def test_model_and_test_size_can_be_selected_independently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            test_directory = output_dir / "instances" / "testing" / "nodes_5"
            test_directory.mkdir(parents=True)
            (test_directory / "benchmark.txt").write_text(
                "15 1\n0 0 0\n3 0 5\n0 4 7\n1 2 6\n3 4 0\n",
                encoding="utf-8",
            )
            (test_directory / "testing_manifest.json").write_text(
                json.dumps({"instances": [{"instance": "benchmark.txt"}]}),
                encoding="utf-8",
            )
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "seed": 10,
                            "tmax_multipliers": [2],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 2,
                            "use_exact": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(
                        {1: 0.9, 2: 0.5, 3: 0.8, 4: 0.6, 5: 0.9}
                    ),
                ) as predictor_mock,
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[([1, 3, 5], 7.0), ([1, 3, 5], 7.0)],
                ),
            ):
                rows = comparison_module.compare_pruned_solutions(
                    settings_path,
                    model_selector="tmax=2,n=4",
                    test_sizes=[5],
                )

            self.assertEqual({row["node_count"] for row in rows}, {5})
            self.assertTrue(
                all(row["model_selector"] == "tmax_2/nodes_4" for row in rows)
            )
            expected_model_path = (
                output_dir
                / "instances"
                / "training"
                / "tmax_2"
                / "nodes_4"
                / "model"
                / "orienteering_gat.pt"
            )
            predictor_mock.assert_called_once_with(
                expected_model_path, device_name="cpu"
            )

    def test_generated_test_selector_selects_exact_tmax_and_node_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            for tmax in (2, 3):
                test_dir = (
                    output_dir
                    / "instances"
                    / "testing"
                    / f"tmax_{tmax}"
                    / "nodes_4"
                )
                test_dir.mkdir(parents=True)
                filename = f"tmax_{tmax}.txt"
                (test_dir / filename).write_text(
                    "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n",
                    encoding="utf-8",
                )
                (test_dir / "testing_manifest.json").write_text(
                    json.dumps({"instances": [{"instance": filename}]}),
                    encoding="utf-8",
                )

            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "generation": {
                            "output_dir": str(output_dir),
                            "test_instance_mode": "generated",
                            "seed": 10,
                            "tmax_multipliers": [2, 3],
                            "node_counts": [4],
                        },
                        "comparison": {
                            "top_k_percent": 50,
                            "grasp_iterations": 1,
                            "use_exact": False,
                            "generate_plots": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(
                    comparison_module,
                    "OrienteeringPredictor",
                    return_value=make_fixed_predictor(
                        {1: 0.9, 2: 0.2, 3: 0.8, 4: 0.9}
                    ),
                ),
                patch.object(
                    comparison_module,
                    "grasp_orienteering",
                    side_effect=[
                        ([1, 2, 4], 5.0),
                        ([1, 3, 4], 7.0),
                    ],
                ),
            ):
                rows = comparison_module.compare_pruned_solutions(
                    settings_path,
                    model_selector="all",
                    test_selector="tmax=2,n=4",
                )

            self.assertEqual(len(rows), 2)
            self.assertTrue(
                all(row["instance"] == "tmax_2.txt" for row in rows)
            )

    def test_complete_graph_features_and_labels(self) -> None:
        graph = build_graph(make_instance(), [1, 3, 4])
        if (
            not isinstance(graph.x, torch.Tensor)
            or not isinstance(graph.edge_index, torch.Tensor)
            or not isinstance(graph.edge_attr, torch.Tensor)
            or not isinstance(graph.global_features, torch.Tensor)
            or not isinstance(graph.y, torch.Tensor)
        ):
            self.fail("A labeled graph should contain all graph features")
        self.assertEqual(tuple(graph.x.shape), (4, 6))
        self.assertEqual(tuple(graph.edge_index.shape), (2, 12))
        self.assertEqual(tuple(graph.edge_attr.shape), (12, 2))
        self.assertEqual(tuple(graph.global_features.shape), (1, 2))
        self.assertEqual(graph.y.tolist(), [1.0, 0.0, 1.0, 1.0])
        self.assertEqual(graph.edge_attr[:, 1].max().item(), 1.0)
        self.assertAlmostEqual(graph.x[0, 3].item(), 4.0)

    def test_plot_fades_nodes_removed_by_gnn(self) -> None:
        figure, axes = plt.subplots()
        try:
            _draw_nodes(make_instance(), axes, faded_nodes={2})
            self.assertEqual(axes.collections[0].get_alpha(), 1.0)
            self.assertEqual(axes.collections[1].get_alpha(), 0.2)
            self.assertEqual(axes.texts[1].get_alpha(), 0.2)
        finally:
            plt.close(figure)

    def test_model_predicts_logits_per_node_for_batched_graphs(self) -> None:
        graphs = [
            build_graph(make_instance(), [1, 2, 4]),
            build_graph(make_instance(), [1, 3, 4]),
        ]
        batch = Batch.from_data_list([cast(BaseData, graph) for graph in graphs])
        model = OrienteeringGAT(ModelConfig(hidden_channels=8, heads=2, dropout=0.0))
        logits = model(batch)
        self.assertEqual(tuple(logits.shape), (8,))
        probabilities = model.probabilities(batch)
        self.assertTrue(torch.all((probabilities >= 0) & (probabilities <= 1)))

    def test_manifest_prefers_exact_solution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            instance_path = root / "instance.txt"
            instance_path.write_text(
                "10 1\n0 0 0\n3 0 5\n0 4 7\n3 4 0\n", encoding="utf-8"
            )
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "instances": [
                            {
                                "instance": "instance.txt",
                                "exact_solution": {"route": [1, 2, 4]},
                                "grasp_solution": {"route": [1, 3, 4]},
                            },
                            {
                                "instance": "instance.txt",
                                "grasp_solution": {"route": [1, 3, 4]},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            examples = load_labeled_instances(manifest_path)
            self.assertEqual(examples[0].label_source, "exact")
            self.assertEqual(examples[0].visited_nodes, (1, 2, 4))
            self.assertEqual(examples[1].label_source, "grasp")
            self.assertEqual(examples[1].visited_nodes, (1, 3, 4))
            dataset = OrienteeringDataset(examples[:1])
            labels = dataset[0].y
            if not isinstance(labels, torch.Tensor):
                self.fail("Labeled dataset graph should contain node labels")
            self.assertEqual(labels.tolist(), [1.0, 1.0, 0.0, 1.0])

    def test_pruning_keeps_mandatory_endpoints_and_original_ids(self) -> None:
        instance = make_instance()
        thresholded = prune_instance(
            instance, {1: 0.01, 2: 0.2, 3: 0.8, 4: 0.01}, threshold=0.5
        )
        self.assertEqual(list(thresholded.vertices), [1, 3, 4])
        self.assertEqual(thresholded.source, 1)
        self.assertEqual(thresholded.sink, 4)

        top_k = prune_instance(
            instance, {1: 0.0, 2: 0.2, 3: 0.8, 4: 0.0}, top_k_percent=50
        )
        self.assertEqual(set(top_k.vertices), {1, 3, 4})

    def test_training_checkpoint_supports_new_instance_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index in range(4):
                instance_path = root / f"instance_{index}.txt"
                instance_path.write_text(
                    f"10 1\n0 0 0\n{3 + index} 0 5\n0 4 7\n3 4 0\n",
                    encoding="utf-8",
                )
                records.append(
                    {
                        "instance": instance_path.name,
                        "exact_solution": {"route": [1, 2 + (index % 2), 4]},
                    }
                )
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({"instances": records}), encoding="utf-8")
            checkpoint_path = root / "model.pt"
            config = TrainConfig(
                train_fraction=0.5,
                validation_fraction=0.25,
                test_fraction=0.25,
                batch_size=2,
                epochs=2,
                patience=1,
                model=ModelConfig(hidden_channels=4, heads=1, dropout=0.0),
            )
            result = train_model(
                manifest_path,
                config,
                checkpoint_path,
                device_name="cpu",
            )
            prediction = predict_instance(make_instance(), checkpoint_path)
            self.assertTrue(checkpoint_path.exists())
            self.assertEqual(result["split_sizes"], {"train": 2, "validation": 1, "test": 1})
            self.assertEqual(set(prediction.probabilities), {1, 2, 3, 4})
            self.assertEqual(len(prediction.ranked_nodes), 4)


if __name__ == "__main__":
    unittest.main()
