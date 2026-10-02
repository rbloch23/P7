# Orienteering Problem tools

The project is organized around a shared 1-based instance format:

- node `1` is the source;
- node `n` is the sink;
- each node line contains `x`, `y`, and `score`;
- the first line contains `budget` and the legacy path-count field.

## Project layout

- Root Python modules: shared OP data model, instance generation, plotting, and
  exact, GRASP, and greedy solvers.
- `example/`: plotting demo and generated example plots.
- `op_gnn/experiment/instances/testing/`: benchmark instances grouped by node
  count for the GNN experiments.
- `op_gnn/`: GNN graph data, model, training, prediction, pruning, and experiment
  comparison modules.
- `settings/`: separate JSON settings for the plotting example and GNN
  experiment.
- `requirements/`: optional dependency lists.
- `tests/`: automated tests.

## Example

```python
from problem import load_instance
from greedy_solver import greedy_orienteering
from grasp_solver import grasp_orienteering, grasp_orienteering_with_history
from plotting import plot_all_solutions, plot_grasp_iterations

instance = load_instance(
    "op_gnn/experiment/instances/testing/nodes_10/example_instance.txt"
)
greedy_route, _ = greedy_orienteering(instance)
grasp_route, _ = grasp_orienteering(instance, seed=42)

plot_all_solutions(
    "op_gnn/experiment/instances/testing/nodes_10/example_instance.txt",
    "testing/plots/example",
    [("greedy", greedy_route), ("grasp", grasp_route)],
)

_, _, grasp_history = grasp_orienteering_with_history(
    instance,
    iterations=25,
    seed=42,
)
plot_grasp_iterations(
    "op_gnn/experiment/instances/testing/nodes_10/example_instance.txt",
    grasp_history,
    "testing/plots/example/grasp_iterations",
    iteration_indices=[0, 4, 9, 24],
)
```

`plot_all_solutions` always writes `instance.png` plus one plot per supplied
route. Every solution plot includes the route score and Euclidean route length.
For a one-call workflow, `plotting.generate_all_plots` runs greedy, GRASP, and
exact and writes all four plots. Set `include_exact=False` when Gurobi is not
available.

`grasp_orienteering_with_history` returns the best route, its score, and the
route produced by every GRASP iteration. `plot_grasp_iterations` overlays the
selected iterations in one image: early routes are translucent, while the
final selected route is darkest. Omitting `iteration_indices` overlays the
complete history. The image includes the final score and route length.

To generate the complete example output, run:

```bash
python example/run_example.py
```

This writes `example/plots/instance.png`, `greedy.png`, `grasp.png`,
`exact.png`, `subtour.png`, and `grasp_iterations_overlay.png`, which contains
five evenly spaced GRASP routes overlaid in different colors and opacities.
The subtour plot shows a source-to-sink route plus a separate closed cycle
through nodes 4, 8, and 3. It includes the cycle score, combined distance,
and budget; the combined distance is checked against the budget.

Custom manifest-based training data may be stored in the root-level
`training/instances/`. The categorized GNN workflow stores its generated
training data and benchmark instances under
`op_gnn/experiment/instances/`, described below.

## Orienteering GNN

The optional `op_gnn` package trains an edge-aware Graph Attention Network to
predict the probability that each node is selected by an OP solver. It uses
the repository's `Instance` data type, Euclidean distances, and the original
1-based node IDs. The source and sink are mandatory in an OP route, so their
labels are positive and pruning always retains them.

Install its dependencies with:

```bash
python -m pip install -r requirements/gnn.txt
```

Run that command using the same Python interpreter that will run the pipeline
(for example, `python -m pip ...` and `python -m op_gnn.run_experiment`). If
you use a virtual environment, activate it first.

If using CUDA, install the PyTorch build matching the target machine before
installing the remaining requirements. The model accepts complete directed
graphs without self-edges; the GAT layers handle their own self-loops. Its six
node features are prize, distance from the source, distance to the sink,
mean/minimum/maximum distance to other nodes. Every directed edge has Euclidean
distance and that distance divided by the largest pairwise distance in its
instance (zero if all coordinates coincide). Budget and node count are stored
as two graph-level features and supplied to each node embedding. Features
retain their problem units apart from normalized edge distance.

### Labeled-instance manifest

Create a JSON file with paths relative to the manifest. Each solver solution
may either be embedded or point to a separate JSON file. Route output from
`solve_exact` and `grasp_orienteering` can be stored directly:

```json
{
  "instances": [
    {
      "instance": "instances/problem_001.txt",
      "exact_solution": {"route": [1, 4, 7, 10]},
      "grasp_solution": {"route": [1, 3, 10]}
    }
  ]
}
```

The manifest path above is illustrative; replace it with the path to an
instance file relative to your manifest.

Use solver `route` node IDs when available; alternatively, a solution object
may contain `visited_nodes` or `visited_vertices`. Those labels produce
`y_i = 1` for visited nodes and `0` otherwise. By default, `prefer_exact`
selects exact labels and uses GRASP only for records without an exact solution.
Choose `--label-source grasp` for a GRASP-only data set or
`--no-grasp-fallback` to require an exact label for every record. At least three
labeled instances are needed for the graph-level train/validation/test split.

The example and experiment have independent configuration files:

```bash
python example/run_example.py
python -m op_gnn.run_experiment --settings settings/experiment.json
```

The example settings in `settings/example.json` control its input instance,
plot output directory, and GRASP plotting parameters. The experiment settings
in `settings/experiment.json` control generation, training, and comparison.
Use the latter for a smaller smoke test by editing counts or epochs, or make a
separate copy of the settings file.

For a separately prepared label manifest, the general trainer remains
available:

```bash
python -m op_gnn.train --manifest data/op_solutions.json \
  --config settings/experiment.json
```

The split is over whole instances to prevent nodes from one graph leaking
across splits. Training uses `BCEWithLogitsLoss` with the negative-to-positive
class ratio as `pos_weight`, selects the checkpoint with the lowest validation
loss, and stops after the configured patience. The saved checkpoint contains
the GAT weights and architecture settings. Test results report node-level
ROC-AUC, precision, recall, and F1 using `probability_threshold`; ROC-AUC is
reported as `null` if the test labels contain only one class.

```python
from op_gnn.predict import predict_instance
from op_gnn.pruning import prune_instance
from problem import load_instance

instance = load_instance(
    "op_gnn/experiment/instances/testing/nodes_10/example_instance.txt"
)
prediction = predict_instance(instance, "checkpoints/orienteering_gat.pt")
print(prediction.probabilities)  # {original_node_id: probability}
print(prediction.ranked_nodes)   # [(node_id, probability), ...], descending

reduced = prune_instance(instance, prediction.probabilities, threshold=0.35)
# Alternative: keep ceil(k% of optional nodes), plus mandatory endpoints.
reduced_top = prune_instance(
    instance, prediction.probabilities, top_k_percent=25
)
```

Pruning produces a smaller `Instance` while preserving the original node IDs,
source, sink, scores, and route budget. It is a candidate reduction step, not a
guarantee that the optimal route remains feasible or is preserved. Threshold
pruning retains optional nodes with `p_i >= threshold`; top-k pruning applies
its percentage only to optional nodes, then always adds source and sink.

### Categorized training, test indexing, and solver comparison

`op_gnn.run_experiment` creates a separate dataset and model for each
`(tmax, node_count)` category configured in `settings/experiment.json`.
Here `tmax` is the route-budget multiplier: the generated budget is
`tmax * distance(source, sink)`. The generated endpoints are not moved.

```bash
python -m op_gnn.run_experiment --action all --selector all
```

The experiment keeps its instance index in this structure:

```text
op_gnn/experiment/
  instances/
    training/
      tmax_2/nodes_32/                     # generated training instances
      tmax_2/nodes_64/
      tmax_3/nodes_32/
      tmax_3/nodes_64/
      model/all_sizes/                     # one model trained on all categories
    testing/
      nodes_21/                            # existing benchmark instances, grouped by size
      nodes_32/
      nodes_64/
      tmax_2/nodes_32/                     # generated test instances (optional mode)
```

Each training category directory receives its own `model/orienteering_gat.pt`.
Test data source is selected by `generation.test_instance_mode`:

- `"published"` (default) indexes the existing paper benchmark instances from
  `generation.test_instances_dir`. It groups them by node count and does not
  generate or modify their source files.
- `"generated"` creates `generation.test_count` new test instances per
  configured `(tmax, node_count)` category. They are saved under
  `instances/testing/tmax_<tmax>/nodes_<size>/`, matching the training
  category layout. Their random seeds are deterministic and separate from the
  training seeds.

The configured `tmax_multipliers` and `node_counts` are shared by generated
training and test data. The generation stage only creates/indexes the selected
test source; it does not solve test instances.

`--selector all` generates/trains all configured category models and the
combined all-sizes model. A category selector generates/trains only that
category's model:

```bash
python -m op_gnn.run_experiment --action all --selector "tmax=2,n=64"
```

The workflow has three independently runnable stages:

1. `generate` creates the categorized training instances and indexes the
   already-downloaded test instances. It does not run either solver.
2. `solve` runs the configured solvers on generated training instances and
   indexed test instances, then saves their routes and results in the
   corresponding `training_manifest.json` and `testing_manifest.json`.
   GRASP results are always saved; exact results are also saved when
   `solving.use_exact` is `true`. Each saved result includes the solver's
   elapsed runtime, which comparison reuses for full-instance runtime metrics.
   Existing solutions and timings are retained, so interrupted runs can be
   resumed; older results without timings are refreshed by the solve step.
3. `train` trains from those saved labels. Select the source with
   `training.label_source`: `"exact"`, `"grasp"`, or `"prefer_exact"`.

Configure the category grid with `generation.tmax_multipliers` and
`generation.node_counts`. Solver behavior is configured under `solving`:
`use_exact` can be set to `false` to skip Gurobi and save GRASP labels only,
and `grasp_iterations` controls GRASP. If exact solving is disabled, set
`training.label_source` to `"grasp"` (or `"prefer_exact"`).

```bash
python -m op_gnn.run_experiment --action generate --selector all
python -m op_gnn.run_experiment --action solve --selector all
python -m op_gnn.run_experiment --action train --selector all
```

`--action all` is a convenience that runs all three stages in order.
Use the same selector for each step to operate on one category, for example
`--selector "tmax=2,n=64"`. Set `training.label_source` before training to
choose which of the saved solutions provides node labels.

Complete generated training categories with matching metadata are kept and
skipped on subsequent generation runs. If generation stopped partway through a
category before writing its metadata, rerunning generation rewrites the
expected `train_*.txt` files deterministically and rebuilds its manifest.
Different existing dataset metadata or unrelated files in a category still
cause an error rather than being overwritten; use a new `generation.output_dir`
to create a separate dataset collection. The test index can only refer to
files already present in the configured test source directory.

Choose the model (`--model-selector`) independently from a test category
(`--test-selector`) or test node count (`--test-size`). For example, compare
only the `tmax=2,n=32` generated test category against the model trained on that
category:

```bash
python -m op_gnn.compare_pruned \
  --model-selector "tmax=2,n=32" \
  --test-selector "tmax=2,n=32"
```

`--test-selector` selects one exact `(tmax, node_count)` test category in
generated mode. With published instances, `tmax` does not apply, so it selects
the published test files for that node count. `--model-selector all` chooses
the combined all-sizes model. Omit `--test-selector` and `--test-size` to
compare against every indexed test category; `--test-size` selects all test
categories having that node count:

```bash
python -m op_gnn.compare_pruned --model-selector all
python -m op_gnn.compare_pruned \
  --model-selector "tmax=2,n=64" \
  --test-size 32 --test-size 66
```

The older `--selector "tmax=2,n=64"` form remains supported as a shortcut that
selects both that category model and its matching 64-node test set. Test sets
can be selected by node count with `--test-size`. In generated mode, if several
`tmax` test categories share a node count, all of those categories are compared.

Run `--action solve` before comparison to cache test-instance solver results
in their testing manifests. Comparison reuses cached full-instance GRASP and
exact solutions (when exact comparison is enabled), while still solving each
GNN-pruned candidate. Cached solver runtimes are used for the full-instance
comparison runtime metrics. If a cached full-instance result or its runtime is
absent, comparison computes it as before.

Set `comparison.use_exact` to `false` to skip Gurobi during comparison and
compare full-instance GRASP with GRASP on GNN-pruned candidates. The percentage
gap then uses full-instance GRASP as its reference and is a relative score
difference, not an optimality gap. Set it to `true` to also compare exact
full/pruned solutions; gaps are reported only when the full-instance exact
solve is proven optimal. `comparison.top_k_percent`
selects the percentage of optional nodes to retain; both mandatory endpoints
are kept. The CSV reports objective, total runtime, solver-only runtime, GNN
inference/pruning time, retained node count, gap, and gap reference. Total
runtime for pruned methods includes GNN inference and pruning. For an exact
reference, percent gap is
`100 * (exact_reference_objective - method_objective) / exact_reference_objective`.
Per-instance results are written under `op_gnn/experiment/comparison.csv` and
method averages to `comparison_summary.json`. Per-instance plots are optional and disabled by
default with `comparison.generate_plots: false`. Enable them in settings or
override the setting for a run with `--plots`; use `--no-plots` to explicitly
skip plots. For example:

```bash
python -m op_gnn.compare_pruned --model-selector all --plots
```

When enabled, example-style plots are saved under
`op_gnn/experiment/plots/`. For an individual model the path includes
`tmax_<multiplier>_nodes_<size>/nodes_<size>/<instance>/`; the all-sizes selector
uses `all/nodes_<size>/<instance>/`. Each folder contains separate
`grasp.png`, `exact.png`, `gnn_grasp.png`, and `gnn_exact.png` images when exact
solving is enabled. Generated test plot paths also include the test
`tmax_<multiplier>/nodes_<size>` category. GNN plots show pruned nodes at lower
opacity while preserving the original instance layout and route styling. An
`instance.png` is also saved for context.
