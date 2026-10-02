"""Generate categorized OP training data and train selected GNN models."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import time
from itertools import product
from pathlib import Path
from typing import Any, Sequence, TypedDict

from grasp_solver import grasp_orienteering
from op_gnn.config import TrainConfig
from op_gnn.train import train_model
from problem import load_instance
from problem_generator import generate_orienteering_instance

ROOT = Path(__file__).resolve().parents[1] # Project root directory is two levels up from this script
SELECTOR_PATTERN = re.compile(r"^tmax=([0-9]+(?:\.[0-9]+)?),n=([0-9]+)$") # Pattern to match category selectors like "tmax=2,n=100"


class Category(TypedDict):
    node_count: int
    tmax: float


def category_name(node_count: int, tmax: float) -> str:
    """Return the categorized training subpath for one multiplier and size."""
    return f"tmax_{tmax:g}/nodes_{node_count}"


def _read_settings(path: str | Path) -> dict[str, Any]:
    settings_path = Path(path)
    if not settings_path.is_absolute():
        settings_path = ROOT / settings_path
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Experiment settings must be a JSON object")
    return settings


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _categories(generation: dict[str, Any]) -> list[Category]:
    """Build the configured Cartesian product of tmax multipliers and sizes."""
    try:
        tmax_values = [float(value) for value in generation["tmax_multipliers"]]
        node_counts = [int(value) for value in generation["node_counts"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "generation must define tmax_multipliers and node_counts arrays"
        ) from error
    if not tmax_values or not node_counts:
        raise ValueError("generation category arrays must not be empty")
    if any(not math.isfinite(value) or value <= 0 for value in tmax_values):
        raise ValueError("Every tmax multiplier must be finite and positive")
    if any(count < 2 for count in node_counts):
        raise ValueError("Every node count must be at least 2")
    if len(set(tmax_values)) != len(tmax_values):
        raise ValueError("generation.tmax_multipliers contains duplicates")
    if len(set(node_counts)) != len(node_counts):
        raise ValueError("generation.node_counts contains duplicates")
    return [
        {"node_count": node_count, "tmax": tmax}
        for tmax, node_count in product(tmax_values, node_counts)
    ]


def select_categories(
    generation: dict[str, Any], selector: str
) -> list[Category]:
    """Select every category or parse a selector such as ``tmax=2,n=100``."""
    categories = _categories(generation)
    if selector == "all":
        return categories
    match = SELECTOR_PATTERN.fullmatch(selector)
    if match is None:
        raise ValueError("selector must be 'all' or have the form 'tmax=2,n=100'")
    requested_tmax = float(match.group(1))
    requested_size = int(match.group(2))
    selected = [
        category
        for category in categories
        if category["tmax"] == requested_tmax
        and category["node_count"] == requested_size
    ]
    if not selected:
        raise ValueError(
            f"No configured category matches {selector}; check "
            "generation.tmax_multipliers and generation.node_counts"
        )
    return selected


def _experiment_directory(generation: dict[str, Any]) -> Path:
    directory = Path(generation["output_dir"])
    return directory if directory.is_absolute() else ROOT / directory


def _category_directory(data_dir: Path, category: Category) -> Path:
    """Return a generated training directory for a model category."""
    return (
        data_dir
        / "instances"
        / "training"
        / category_name(category["node_count"], category["tmax"])
    )


def _test_category_directory(
    data_dir: Path, node_count: int, tmax: float | None = None
) -> Path:
    """Return a test category directory for published or generated instances."""
    test_root = data_dir / "instances" / "testing"
    if tmax is not None:
        test_root /= f"tmax_{tmax:g}"
    return test_root / f"nodes_{node_count}"


def _index_test_instances(
    generation: dict[str, Any],
    data_dir: Path,
) -> dict[int, Path]:
    """Index existing test instances by size without generating test data.

    Files already in the experiment's ``nodes_<n>`` test folder are used
    directly. Files from an external source are symlinked into that layout.
    """
    source_dir = Path(
        generation.get(
            "test_instances_dir", "op_gnn/experiment/instances/testing"
        )
    )
    if not source_dir.is_absolute():
        source_dir = ROOT / source_dir
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Test instance directory does not exist: {source_dir}")

    manifests: dict[int, list[dict[str, str]]] = {}
    test_directories: dict[int, Path] = {}
    source_files = sorted(source_dir.rglob("*.txt"))
    generated_test_root = data_dir / "instances" / "testing"
    if source_dir.resolve() == generated_test_root.resolve():
        source_files = [
            path
            for path in source_files
            if not path.relative_to(source_dir).parts[0].startswith("tmax_")
        ]
    if not source_files:
        raise FileNotFoundError(f"No .txt test instances found in {source_dir}")
    for source_path in source_files:
        instance = load_instance(source_path)
        node_count = len(instance.vertices)
        test_dir = _test_category_directory(data_dir, node_count)
        test_directories[node_count] = test_dir
        relative_source = source_path.relative_to(source_dir)
        if source_path.parent.resolve() == test_dir.resolve():
            indexed_path = source_path
        else:
            indexed_path = test_dir / relative_source
        indexed_path.parent.mkdir(parents=True, exist_ok=True)

        resolved_source = source_path.resolve()
        if indexed_path.resolve() == resolved_source:
            pass
        elif indexed_path.is_symlink():
            if indexed_path.resolve() != resolved_source:
                raise FileExistsError(
                    f"Test index points to a different source: {indexed_path}"
                )
        elif indexed_path.exists():
            if (
                not indexed_path.is_file()
                or indexed_path.read_bytes() != resolved_source.read_bytes()
            ):
                raise FileExistsError(
                    f"Refusing to replace an existing test index entry: {indexed_path}"
                )
        else:
            try:
                indexed_path.symlink_to(resolved_source)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                shutil.copyfile(resolved_source, indexed_path)

        manifests.setdefault(node_count, []).append(
            {"instance": indexed_path.relative_to(test_dir).as_posix()}
        )

    for node_count, test_dir in test_directories.items():
        manifest_path = test_dir / "testing_manifest.json"
        existing_records: dict[str, dict[str, Any]] = {}
        if manifest_path.exists():
            existing_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            old_records = (
                existing_manifest.get("instances")
                if isinstance(existing_manifest, dict)
                else None
            )
            if not isinstance(old_records, list):
                raise ValueError(f"Invalid testing manifest: {manifest_path}")
            existing_records = {
                record["instance"]: record
                for record in old_records
                if isinstance(record, dict)
                and isinstance(record.get("instance"), str)
            }
        indexed_records = [
            {**existing_records.get(record["instance"], {}), **record}
            for record in manifests[node_count]
        ]
        _write_json(
            manifest_path,
            {"instances": indexed_records},
        )
    return test_directories


def _generate_test_instances(
    generation: dict[str, Any],
    data_dir: Path,
    categories: Sequence[Category],
) -> None:
    """Generate deterministic test instances in the same categories as training."""
    count_test = int(generation.get("test_count", 100))
    if count_test < 1:
        raise ValueError("generation.test_count must be positive")

    all_categories = _categories(generation)
    for category in categories:
        category_index = all_categories.index(category)
        test_dir = _test_category_directory(
            data_dir, category["node_count"], category["tmax"]
        )
        manifest_path = test_dir / "testing_manifest.json"
        metadata_path = test_dir / "dataset.json"
        configured_seed = (
            int(generation["seed"])
            + 1_000_000_000
            + category_index * 1_000_000
        )
        expected_metadata = {
            **category,
            "test_count": count_test,
            "split": "testing",
        }
        seed = configured_seed
        if metadata_path.exists():
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            existing_seed = (
                existing.get("seed") if isinstance(existing, dict) else None
            )
            metadata_matches = isinstance(existing, dict) and all(
                existing.get(key) == value
                for key, value in expected_metadata.items()
            )
            seed_matches = False
            if isinstance(existing_seed, int) and not isinstance(existing_seed, bool):
                seed_matches = (
                    (
                        existing_seed
                        - int(generation["seed"])
                        - 1_000_000_000
                    )
                    % 1_000_000
                    == 0
                )
            if not metadata_matches or not seed_matches:
                raise FileExistsError(
                    f"{test_dir} contains a different generated test set; "
                    "adjust generation settings or select a new output_dir"
                )
            assert isinstance(existing_seed, int)
            seed = existing_seed
            if manifest_path.exists():
                print(
                    f"Keeping existing generated test category "
                    f"tmax_{category['tmax']:g}/nodes_{category['node_count']}"
                )
                continue

        expected_names = {
            f"test_{index + 1:04d}.txt" for index in range(count_test)
        }
        allowed_names = expected_names | {
            "dataset.json",
            "dataset.json.tmp",
            "testing_manifest.json",
            "testing_manifest.json.tmp",
            ".DS_Store",
        }
        if test_dir.exists():
            unexpected = sorted(
                entry.name
                for entry in test_dir.iterdir()
                if entry.name not in allowed_names
            )
            if unexpected:
                raise FileExistsError(
                    f"{test_dir} contains unrelated files: "
                    f"{', '.join(unexpected[:5])}"
                )
            non_regular = sorted(
                entry.name
                for entry in test_dir.iterdir()
                if entry.name in expected_names
                and (not entry.is_file() or entry.is_symlink())
            )
            if non_regular:
                raise FileExistsError(
                    f"Cannot safely overwrite generated test instances in "
                    f"{test_dir}: {', '.join(non_regular[:5])}"
                )

        test_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, object]] = []
        for index in range(count_test):
            instance_name = f"test_{index + 1:04d}.txt"
            generate_orienteering_instance(
                test_dir / instance_name,
                n_nodes=category["node_count"],
                map_size=float(generation["map_size"]),
                seed=seed + index,
                tmax=category["tmax"],
            )
            records.append({"instance": instance_name, "seed": seed + index})
        _write_json(manifest_path, {"instances": records})
        _write_json(metadata_path, {**expected_metadata, "seed": seed})
        print(
            f"tmax_{category['tmax']:g}/nodes_{category['node_count']}: "
            f"generated {count_test} test instances"
        )


def generate_datasets(
    settings: dict[str, Any], selector: str = "all"
) -> list[Path]:
    """Generate categorized training instances and index existing test files."""
    generation = settings["generation"]
    count_train = int(generation["train_count"])
    if count_train < 3:
        raise ValueError("Need at least 3 training instances per category")

    data_dir = _experiment_directory(generation)
    categories = select_categories(generation, selector)
    test_mode = generation.get("test_instance_mode", "published")
    if test_mode == "published":
        _index_test_instances(generation, data_dir)
    elif test_mode == "generated":
        _generate_test_instances(generation, data_dir, categories)
    else:
        raise ValueError(
            "generation.test_instance_mode must be 'published' or 'generated'"
        )
    generated_directories: list[Path] = []

    all_categories = _categories(generation)
    for category in categories:
        category_index = all_categories.index(category)
        category_dir = _category_directory(data_dir, category)
        train_manifest_path = category_dir / "training_manifest.json"
        metadata_path = category_dir / "dataset.json"
        expected_metadata = {
            **category,
            "train_count": count_train,
            "seed": int(generation["seed"]) + category_index * 1_000_000,
        }
        category_seed = expected_metadata["seed"]
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata_seed = metadata.get("seed") if isinstance(metadata, dict) else None
            expected_fields_match = isinstance(metadata, dict) and all(
                metadata.get(key) == value
                for key, value in expected_metadata.items()
                if key != "seed"
            )
            same_generation_seed = (
                isinstance(metadata_seed, int)
                and (metadata_seed - int(generation["seed"])) % 1_000_000 == 0
            )
            if not expected_fields_match or not same_generation_seed:
                raise FileExistsError(
                    f"{category_dir} contains a different dataset; change "
                    "generation.output_dir to preserve both datasets"
                )
            assert isinstance(metadata_seed, int)
            category_seed = metadata_seed
            if train_manifest_path.exists():
                generated_directories.append(category_dir)
                print(f"Keeping existing category {category_name(**category)}")
                continue
            print(
                f"Resuming incomplete category {category_name(**category)}: "
                "training manifest is missing"
            )

        expected_instance_names = {
            f"train_{index + 1:04d}.txt" for index in range(count_train)
        }
        resumable_metadata_names = {
            "dataset.json",
            "dataset.json.tmp",
            "training_manifest.json",
            "training_manifest.json.tmp",
        }
        if category_dir.exists():
            unexpected_entries = [
                entry.name
                for entry in category_dir.iterdir()
                if entry.name not in expected_instance_names
                and entry.name not in resumable_metadata_names
                and entry.name != ".DS_Store"
            ]
            if unexpected_entries:
                raise FileExistsError(
                    f"{category_dir} contains files that are not part of this "
                    f"generated category: {', '.join(sorted(unexpected_entries)[:5])}; "
                    "move them or choose a new generation.output_dir"
                )
            unexpected_instance_types = [
                entry.name
                for entry in category_dir.iterdir()
                if entry.name in expected_instance_names
                and (not entry.is_file() or entry.is_symlink())
            ]
            if unexpected_instance_types:
                raise FileExistsError(
                    f"Cannot safely overwrite non-regular generated instances in "
                    f"{category_dir}: {', '.join(sorted(unexpected_instance_types)[:5])}"
                )
        category_dir.mkdir(parents=True, exist_ok=True)
        train_records: list[dict[str, object]] = []
        train_records: list[dict[str, object]] = []
        for index in range(count_train):
            instance_seed = category_seed + index
            instance_path = category_dir / f"train_{index + 1:04d}.txt"
            generate_orienteering_instance(
                instance_path,
                n_nodes=category["node_count"],
                map_size=float(generation["map_size"]),
                seed=instance_seed,
                tmax=category["tmax"],
            )
            train_records.append({"instance": instance_path.name})
            print(
                f"{category_name(**category)}: generated "
                f"training {index + 1}/{count_train}"
            )

        _write_json(train_manifest_path, {"instances": train_records})
        _write_json(
            category_dir / "dataset.json",
            {**expected_metadata, "seed": category_seed},
        )
        generated_directories.append(category_dir)

    return generated_directories


def _solve_manifest(
    manifest_path: Path,
    instance_directory: Path,
    solving: dict[str, Any],
    default_seed: int,
    split_name: str,
) -> dict[str, int]:
    """Add configured solver results to one training or testing manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("instances") if isinstance(manifest, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(f"{split_name.capitalize()} manifest has no instances: {manifest_path}")

    use_exact = bool(solving.get("use_exact", True))
    grasp_iterations = int(solving.get("grasp_iterations", 100))
    if grasp_iterations < 1:
        raise ValueError("solving.grasp_iterations must be positive")
    solved = {"exact": 0, "grasp": 0}
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("instance"), str):
            raise ValueError(f"Invalid {split_name} record {index} in {manifest_path}")
        instance_path = instance_directory / record["instance"]
        instance = load_instance(instance_path)
        instance_seed = int(record.get("seed", default_seed + index))

        exact_solution = record.get("exact_solution")
        exact_runtime = (
            exact_solution.get("runtime_seconds")
            if isinstance(exact_solution, dict)
            else None
        )
        if use_exact and (
            not isinstance(exact_runtime, (int, float))
            or isinstance(exact_runtime, bool)
            or not math.isfinite(exact_runtime)
            or exact_runtime < 0
        ):
            from exact_solver import solve_exact

            started = time.perf_counter()
            exact_result = solve_exact(instance)
            runtime_seconds = time.perf_counter() - started
            if not exact_result["optimal"]:
                raise RuntimeError(
                    f"Gurobi did not prove an optimal {split_name} solution for "
                    f"{instance_path}"
                )
            record["exact_solution"] = {
                "route": exact_result["route"],
                "score": exact_result["score"],
                "objective": exact_result["objective"],
                "length": exact_result["length"],
                "optimal": exact_result["optimal"],
                "mip_gap": exact_result["mip_gap"],
                "runtime_seconds": runtime_seconds,
            }
            solved["exact"] += 1
            _write_json(manifest_path, manifest)

        grasp_solution = record.get("grasp_solution")
        grasp_runtime = (
            grasp_solution.get("runtime_seconds")
            if isinstance(grasp_solution, dict)
            else None
        )
        if (
            not isinstance(grasp_runtime, (int, float))
            or isinstance(grasp_runtime, bool)
            or not math.isfinite(grasp_runtime)
            or grasp_runtime < 0
        ):
            started = time.perf_counter()
            route, score = grasp_orienteering(
                instance,
                iterations=grasp_iterations,
                seed=instance_seed,
            )
            runtime_seconds = time.perf_counter() - started
            record["grasp_solution"] = {
                "route": route,
                "score": score,
                "runtime_seconds": runtime_seconds,
            }
            solved["grasp"] += 1
            _write_json(manifest_path, manifest)

        print(
            f"{instance_directory.name}: solved "
            f"{split_name} {index + 1}/{len(records)}"
        )
    return solved


def solve_datasets(
    settings: dict[str, Any],
    category_directories: Sequence[Path],
) -> dict[str, int]:
    """Add configured exact and GRASP routes to training and test manifests."""
    solving = settings.get("solving", {})
    generation = settings["generation"]
    solved = {"exact": 0, "grasp": 0}

    for category_dir in category_directories:
        manifest_path = category_dir / "training_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No generated training manifest at {manifest_path}; "
                "run with --action generate first"
            )
        dataset_metadata = json.loads(
            (category_dir / "dataset.json").read_text(encoding="utf-8")
        )
        results = _solve_manifest(
            manifest_path,
            category_dir,
            solving,
            int(dataset_metadata["seed"]),
            "training",
        )
        solved["exact"] += results["exact"]
        solved["grasp"] += results["grasp"]

    test_mode = generation.get("test_instance_mode", "published")
    test_root = _experiment_directory(generation) / "instances" / "testing"
    test_manifests: list[Path] = []
    if test_mode == "published":
        category_metadata = [
            json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
            for directory in category_directories
        ]
        node_counts = {int(metadata["node_count"]) for metadata in category_metadata}
        test_manifests = [
            test_root / f"nodes_{node_count}" / "testing_manifest.json"
            for node_count in sorted(node_counts)
        ]
    elif test_mode == "generated":
        category_metadata = [
            json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
            for directory in category_directories
        ]
        test_manifests = [
            test_root
            / f"tmax_{float(metadata['tmax']):g}"
            / f"nodes_{int(metadata['node_count'])}"
            / "testing_manifest.json"
            for metadata in category_metadata
        ]
    else:
        raise ValueError(
            "generation.test_instance_mode must be 'published' or 'generated'"
        )

    for index, manifest_path in enumerate(dict.fromkeys(test_manifests)):
        if not manifest_path.exists():
            if test_mode == "generated":
                raise FileNotFoundError(
                    f"No generated testing manifest at {manifest_path}; "
                    "run with --action generate first"
                )
            continue
        results = _solve_manifest(
            manifest_path,
            manifest_path.parent,
            solving,
            int(generation["seed"]) + 2_000_000_000 + index * 1_000_000,
            "testing",
        )
        solved["exact"] += results["exact"]
        solved["grasp"] += results["grasp"]

    return solved


def train_models(
    settings: dict[str, Any],
    category_directories: Sequence[Path],
    device: str | None = None,
    include_all_sizes: bool = True,
) -> dict[str, object]:
    """Train category GNNs and optionally one model across all sizes."""
    generation = settings["generation"]
    training_settings = dict(settings["training"])
    label_source = training_settings.pop("label_source")
    train_config = TrainConfig.from_dict(training_settings)

    data_dir = _experiment_directory(generation)
    training_root = data_dir / "instances" / "training"
    category_results: dict[str, object] = {}
    combined_records: list[dict[str, object]] = []

    for category_dir in category_directories:
        metadata = json.loads(
            (category_dir / "dataset.json").read_text(encoding="utf-8")
        )
        name = category_name(int(metadata["node_count"]), float(metadata["tmax"]))
        manifest_path = category_dir / "training_manifest.json"
        result = train_model(
            manifest_path,
            config=train_config,
            checkpoint_path=category_dir / "model" / "orienteering_gat.pt",
            label_source=label_source,
            allow_grasp_fallback=label_source == "prefer_exact",
            device_name=device,
        )
        category_results[name] = result

        if include_all_sizes:
            records = json.loads(manifest_path.read_text(encoding="utf-8"))["instances"]
            for record in records:
                combined_records.append(
                    {
                        **record,
                        "instance": os.path.relpath(
                            category_dir / record["instance"], training_root
                        ),
                    }
                )

    results: dict[str, object] = {"categories": category_results}
    if include_all_sizes:
        combined_manifest = training_root / "training_manifest.json"
        _write_json(combined_manifest, {"instances": combined_records})
        combined_checkpoint = (
            training_root / "model" / "all_sizes" / "orienteering_gat.pt"
        )
        results["all_sizes"] = train_model(
            combined_manifest,
            config=train_config,
            checkpoint_path=combined_checkpoint,
            label_source=label_source,
            allow_grasp_fallback=label_source == "prefer_exact",
            device_name=device,
        )
        _write_json(training_root / "model" / "training_summary.json", results)
    return results


def run_experiment(
    settings_path: str | Path = "settings/experiment.json",
    device: str | None = None,
    action: str = "all",
    selector: str = "all",
) -> dict[str, object]:
    """Generate instances, solve them, and/or train selected GNN models."""
    settings = _read_settings(settings_path)
    if action not in {"generate", "solve", "train", "all"}:
        raise ValueError("action must be 'generate', 'solve', 'train', or 'all'")
    selected_categories = select_categories(settings["generation"], selector)
    if action in {"generate", "all"}:
        category_directories = generate_datasets(settings, selector)
    else:
        category_directories = [
            _category_directory(_experiment_directory(settings["generation"]), category)
            for category in selected_categories
        ]
        for directory in category_directories:
            if not (directory / "training_manifest.json").exists():
                raise FileNotFoundError(
                    f"No generated dataset at {directory}; run with --action generate"
                )

    result: dict[str, object] = {
        "action": action,
        "selector": selector,
        "categories": [str(path) for path in category_directories],
    }
    if action in {"solve", "all"}:
        result["solutions"] = solve_datasets(settings, category_directories)
    if action in {"train", "all"}:
        label_source = settings["training"]["label_source"]
        if label_source not in {"exact", "grasp", "prefer_exact"}:
            raise ValueError(
                "training.label_source must be 'exact', 'grasp', or 'prefer_exact'"
            )
        solving = settings.get("solving", {})
        if label_source == "exact" and not bool(solving.get("use_exact", True)):
            raise ValueError(
                "training.label_source is 'exact' but solving.use_exact is false"
            )
        for directory in category_directories:
            manifest = json.loads(
                (directory / "training_manifest.json").read_text(encoding="utf-8")
            )
            records = manifest.get("instances", [])

            def has_requested_label(record: object) -> bool:
                if not isinstance(record, dict):
                    return False
                if label_source == "exact":
                    return "exact_solution" in record
                if label_source == "grasp":
                    return "grasp_solution" in record
                return "exact_solution" in record or "grasp_solution" in record

            if not records or any(not has_requested_label(record) for record in records):
                raise ValueError(
                    f"Required solution labels are missing from {directory}; "
                    "run --action solve before training"
                )
        result["training"] = train_models(
            settings,
            category_directories,
            device,
            include_all_sizes=selector == "all",
        )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default="settings/experiment.json")
    parser.add_argument(
        "--action",
        choices=("generate", "solve", "train", "all"),
        default="all",
        help="generate instances, solve and save labels, train models, or run all steps",
    )
    parser.add_argument(
        "--selector",
        default="all",
        help="train all category and all-sizes models, or select e.g. tmax=2,n=100",
    )
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_experiment(args.settings, args.device, args.action, args.selector),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
