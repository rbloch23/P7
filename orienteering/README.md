# Orienteering experiments

Generate instances, solve them with GRASP or Exact, train a GAT, evaluate pruning, and plot saved results.

## Setup

Use Python 3.10 or newer. Extract the ZIP and open a terminal in the folder containing `run.py`.

```bash
python -m pip install -r requirements.txt
```

For Exact or GAT+Exact solving:

```bash
python -m pip install -r requirements-exact.txt
```

Exact solving requires a working Gurobi licence. Training requires PyTorch. Settings and instance inputs are assumed correct; runtime and cache-compatibility checks remain.

## Settings

Edit `settings/settings.json`. Use `settings/integration.json` for a smaller example. The main example generates 250 training and 50 testing instances per n/Tmax combination, so check the counts before running.

- `generation`: node counts, Tmax ratios, instance counts, seed and instance directories.
- `solve`: training/testing inputs, solver selection, GRASP/Exact parameters and time limit.
- `train`: label source, optional input override and model parameters, including `pos_weight`.
- `evaluation`: comparison methods and pruning settings.
- `plotting`: split, input selection and histogram `bins`.
- `analysis`: GRASP iteration checkpoints, k values, split and optional input.
- `output_directory`: destination for generated artifacts.
- `experiment.stages`: stages used when `--stage` is omitted.

Tmax is a ratio: `budget = tmax * map_size`. Input selection uses either a grid or a folder:

```json
{"mode": "grid", "n": [100], "tmax": [2]}
```

```json
{"mode": "folder", "directory": "instances/testing/tmax_2/n_100"}
```

Grid mode optionally accepts `directory`; otherwise it uses the split's generation directory. Omitted grid dimensions select all available values. Folder loading is recursive. Training inherits the training solve input unless `train.input` is supplied. There is no instance-ID or first-N selector.

## Computation stages

Run in order when starting without saved artifacts:

```bash
python run.py --stage scenarios
python run.py --stage solve
python run.py --stage train
python run.py --stage evaluate
```

| Stage | Purpose |
|---|---|
| `scenarios` | Generate instances. |
| `solve` | Solve selected training/testing instances and cache results. |
| `train` | Build labels from saved training solutions and train the GAT. |
| `evaluate` | Compare saved baselines and run GAT pruning plus Exact when selected. |
| `all` | Run the four stages above, without plotting. |

```bash
python run.py --stage all
python run.py --settings settings/integration.json --stage all
```

Training needs saved labels. GAT evaluation needs a compatible checkpoint. Repeated compatible solves reuse cached results. Changing only the time limit retries timed-out solvers, not completed solutions.

## Plotting stages

```bash
python run.py --stage plot_instances
python run.py --stage plot_instance_analytics
python run.py --stage plot_general_analytics
```

| Stage | Included plots |
|---|---|
| `plot_instances` | Instance maps and available saved Exact, GRASP and GAT+Exact routes. |
| `plot_instance_analytics` | Per-instance importance, pruning-count and chord diagnostics. |
| `plot_general_analytics` | Score/runtime boxplots, importance histogram, average pruning diagnostics and route retention. |
| `plot` | All three plotting groups. |

Plotting uses saved results; it does not solve or run model inference. Missing optional methods are skipped with messages. GAT analytics need saved importance scores; route retention also needs an Exact route.

Select plotting inputs from settings or override them on the command line:

```bash
python run.py --stage plot --n 100 --tmax 2
python run.py --stage plot_instances --plot-folder instances/testing/tmax_2/n_100
python run.py --stage plot_instance_analytics --n 50 100 --tmax 2 3 --plot-split testing
```

Use either `--plot-folder` or paired `--n` and `--tmax`. Lists select all matching combinations. `--plot-split` accepts `training`, `testing` or `both`; use one split for a folder containing only that split's instances.

The score boxplot uses `100 * (method_score - exact_score) / abs(exact_score)`: a score of 80 versus Exact 100 gives **-20%**. Undefined deviations are omitted; runtimes remain in seconds. The importance histogram always spans 0 to 1, with its bin count set by `plotting.bins`.

## GRASP analysis

```bash
python run.py --stage grasp_analysis
python run.py --stage grasp_test
python run.py --stage grasp_count
```

These compute or reuse GRASP trajectories and plot, respectively, score/length statistics, visited-node counts, and distinct-solution counts. Configure `analysis.iterations`, `analysis.k_values`, `analysis.split` and optional `analysis.input`. The same folder or n/Tmax CLI selectors can override analysis inputs; analysis splits are training or testing only.

## Command-line options

| Option | Purpose |
|---|---|
| `--help` | Show usage and stage names. |
| `--settings PATH` | Choose settings; default is `settings/settings.json`. |
| `--stage NAME` | Choose a stage; repeat for multiple stages. |
| `--plot-folder PATH` | Select an instance folder for plotting or GRASP analysis. |
| `--n N [N ...]` | Select node counts; use with `--tmax`. |
| `--tmax R [R ...]` | Select Tmax ratios; use with `--n`. |
| `--plot-split SPLIT` | Override the plotting/analysis split. |
| `--profile PATH` | Save cProfile statistics for the requested run. |

Stages run in dependency order. `--smoke`, `--test` and `--validate` are not supported.

## Files and outputs

The ZIP contains only application source, settings, dependency lists and this README. No instances, results, models, plots, tests or historical notes are included. Required output folders are created by the stages.

Instances, solutions and plots are grouped by `tmax_<ratio>/n_<count>`. Plots are under `<output_directory>/plots/<split>/`. Per-instance plots have an additional instance folder; aggregate plots are separate for each n/Tmax group.

Project-owned saved paths are relative to the project root, so move the whole project folder together. External absolute paths must remain accessible. Changing solver, model or pruning settings may require rerunning downstream stages before plotting.

## Gap versus runtime-improvement scatterplot

Run `python run.py --stage plot_general_analytics` (or `--stage plot`).
The existing `--n`, `--tmax`, `--plot-folder`, and `--plot-split` selectors apply.
Each split/n/Tmax group receives `gap_runtime_scatter.png` alongside the boxplots.
Each dot is one instance/method pair, with separate series for GRASP and GAT+Exact.

- X: `100 * (exact_runtime - method_runtime) / exact_runtime`; positive means faster.
- Y: `100 * (exact_score - method_score) / abs(exact_score)`; positive means worse.
- Lower-right is preferable. Negative improvements and negative gaps are retained.
- This gap sign is opposite to the existing score-deviation boxplot.
- Saved total runtimes are used, including inference, pruning and solving for GAT+Exact.
- A saved Exact reference and at least one comparison method are required per instance.
  Missing other methods do not discard a valid pair. Invalid/undefined values are omitted.
- Zero Exact score gives gap zero only when both scores are zero. Exact runtime must be positive.
- Saved Exact incumbents are not assumed optimal; proof/status metadata is preserved.
  Existing timeout-policy eligibility and artifact compatibility checks are unchanged.
- The `.png.comparison.json` sidecar records every plotted dot, instance ID, source
  score/runtime, reference optimality flag, and omission reason. The selection sidecar
  records the selected instances. No solving or inference occurs during plotting.

## Elbow plots without peak annotations

Run `python run.py --stage plot_elbow_no_peaks` to generate the existing two-panel
per-instance pruning/elbow plots without local-peak markers, the selected-peak
star/legend entry, diagnostic elbow line, or no-significant-peak annotation.
The actual pruning-threshold line is also hidden. Node colours, node counts,
the chord, and the weighted chord-distance curve remain visible. Peak calculation
and pruning decisions are unchanged; diagnostic JSON retains peak information
and records `show_peaks: false`.

Outputs are named `node_importance_no_peaks.png` in each instance plot folder,
so existing annotated `node_importance.png` plots are not overwritten.
The original `--stage plot_instance_analytics` command remains unchanged.
The new command is opt-in and is not added to the `plot` alias.
Existing `--n`, `--tmax`, `--plot-folder`, and `--plot-split` selectors apply.
The gap/runtime scatterplot addition is retained.

## Parameter-named GAT checkpoints

`python run.py --stage train` saves the model under `output/models/` (or your
configured output directory), using the actual eligible input graphs:

- Single group: `gat_n_50_tmax_2_train_250.pt`
- Mixed groups: `gat_n_50-100_tmax_2-2.5_train_500.pt`
- Matching metadata: `<model-stem>.metadata.json`

The count is the total number of distinct eligible instances supplied to training
BEFORE the internal validation split, not the generation count or count per group.
Instances excluded by the existing label/timeout policy are not counted.
Both optimization and validation counts remain separately recorded in metadata.
Node counts and Tmax ratios are sorted and deduplicated; `2` and `2.0` select the
same model. Tmax is the actual budget/map_size ratio, not an absolute budget.
Retraining the same parameter combination replaces that checkpoint. Use separate
output directories to preserve runs with different seeds/hyperparameters or datasets.

Load an existing named model without training:

```bash
python run.py --stage evaluate --model-n 50 --model-tmax 2.0 --model-training-count 250
python run.py --stage evaluate --model-n 50 100 --model-tmax 2.0 2.5 --model-training-count 500
```

All three model selectors are required together. They select a model, NOT testing
instances. The existing `--n` and `--tmax` flags still select plot inputs only.
The same model selectors can be used for plotting saved GAT evaluation results;
those results must have been generated with the selected checkpoint.

Alternatively, add this optional key inside the existing `train` settings object:

```json
"checkpoint": {"n": [50], "tmax": [2.0], "training_count": 250}
```

CLI model selectors override this setting. Without a selector, evaluation and
plotting use the last successfully trained named model via `active_model.json`.
If no active pointer exists, the old `gat_model.pt` remains the fallback. Older
fixed-name checkpoints are not automatically renamed or guessed from parameters.
A missing explicitly selected model raises an error; it never silently retrains
or falls back to a different checkpoint. Architecture, feature-schema, training
settings and dataset-provenance checks remain unchanged: matching filename
parameters alone do not establish compatibility. Keep the corresponding training
inputs/settings and solved training inventory available for provenance validation.
When training with a model selector, it must match the actual eligible inputs.

Run the lightweight regression checks with `python -m unittest discover -s tests -v`.

## Evaluate multiple GRASP variants

Run a standalone parameter sweep on the testing inputs selected by
`solve.testing.input`, without loading/training a GAT or overwriting baseline solves:

```bash
python run.py --stage evaluate_grasp --grasp-alphas 0.1 0.2 0.5 --grasp-iterations 100 400 1000
```

This evaluates all nine alpha/iteration combinations on every selected testing
instance. Duplicate values are removed. Alpha must be in [0,1] and iterations
must be positive integers. Both CLI lists are required together.
The testing GRASP seed and k are held fixed across variants; the existing
per-solver time limit and timeout policy apply independently to each run.
Runtime includes GRASP construction and local search, with instances in memory.
This is a single-seed comparison, not a multi-seed statistical evaluation.

Alternatively add the following key inside the existing `evaluation` object:

```json
"grasp_variants": {
  "alphas": [0.1, 0.2, 0.5],
  "iterations": [100, 400, 1000]
}
```

Then `python run.py --stage evaluate_grasp` runs the sweep alone, or the usual
`python run.py --stage evaluate` runs the configured baseline evaluation followed
by the sweep. The latter still requires all usual baseline evaluation inputs,
including a compatible GAT if gat_exact is enabled. CLI lists override the grid
in settings. With no grid configured, normal evaluation is unchanged.
`--n` and `--tmax` remain plotting selectors; they do not change sweep inputs.

Outputs are isolated under:

- `output/results/grasp_variants/<run-fingerprint>/comparison.json`: per-instance
  routes, scores, runtimes, parameters, outcomes, gaps and runtime improvements.
- The same folder's `summary.json`: per-variant means, coverage/timeout counts,
  and common instance IDs. Per-group summaries are also saved under testing/Tmax/n.
- `output/plots/grasp_variants/<run-fingerprint>/testing/tmax_*/n_*/grasp_variants_gap_runtime_scatter.png`:
  one dot per instance per variant, with a distinct labelled series per variant.
  A comparison JSON sidecar preserves all plotted values and instance IDs.

Saved Exact results are reused only after existing compatibility checks. If
Exact is unavailable, scores and runtimes are still recorded, but Exact-relative
metrics are null and no dot is drawn. No new Exact solves are started.
Gap is `100*(exact_score-score)/abs(exact_score)`; runtime improvement is
`100*(exact_runtime-runtime)/exact_runtime`. Positive gap means worse reward;
positive runtime improvement means faster. Saved Exact incumbents are not assumed
optimal; the proof flag is recorded. Zero-reference/undefined metrics remain null
(except zero gap when both scores are zero).

Summaries use available results per variant and report their denominators, since
timeouts can produce unequal coverage. Use `common_instance_ids` for a paired
comparison. Timeout incumbents are included only with `keep_incumbent`.
Sweeps rerun on invocation, replacing outputs for the same parameter/input/reference
fingerprint; they do not alter training labels, baseline results, or GAT checkpoints.
Existing baseline plot commands are unchanged; sweep plots are generated separately.

## Separate score and runtime boxplots

`python run.py --stage plot_general_analytics` produces two independent images
per selected n/Tmax/split group: `score_boxplot.png` and `runtime_boxplot.png`.
The score plot hides the Exact box/category but still uses saved Exact scores
as the reference. GRASP and GAT+Exact deviation formulas, observations, pairing,
zero-reference handling and timeout policies are unchanged. The zero-reference
horizontal guide remains. The runtime plot continues to show Exact alongside
the other methods. JSON sidecars retain all computed method values, including
Exact, and explicitly list displayed and hidden methods. No solving is required.
