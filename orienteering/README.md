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
the chord, and the signed chord-distance curve remain visible. Peak calculation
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

## Separate score and runtime boxplots

`python run.py --stage plot_general_analytics` produces two independent images
per selected n/Tmax/split group: `score_boxplot.png` and `runtime_boxplot.png`.
The score plot hides the Exact box/category but still uses saved Exact scores
as the reference. GRASP and GAT+Exact deviation formulas, observations, pairing,
zero-reference handling and timeout policies are unchanged. The zero-reference
horizontal guide remains. The runtime plot continues to show Exact alongside
the other methods. JSON sidecars retain all computed method values, including
Exact, and explicitly list displayed and hidden methods. No solving is required.

## Named GRASP methods in the normal pipeline

The old `evaluate_grasp` sweep and `--grasp-alphas`/`--grasp-iterations` flags
have been removed. Variants are now solved once by `solve`, cached alongside
Exact and baseline GRASP, and reused by evaluation and all standard comparisons.
Remove `evaluate_grasp` from experiment.stages and evaluation.grasp_variants
from old settings. Old standalone sweep artifacts are not imported.

Add this key INSIDE your existing `solve` object:

```json
"grasp_variants": [
  {"name": "fast", "alpha": 0.1, "iterations": 100},
  {"name": "thorough", "alpha": 0.3, "iterations": 1000}
]
```

The methods are `grasp`, `grasp_fast`, and `grasp_thorough`. Each variant inherits
unspecified seed, k, tau, alpha and iterations from the existing split-specific
baseline settings. The normal per-instance seed offset is applied independently
to each method. This list defines explicit settings, not a Cartesian product.
Use `[]` or null to disable extra methods. A split-to-list object is also supported:
`"grasp_variants": {"training": [], "testing": [{"name":"fast","alpha":0.1,"iterations":100}]}`.

In solve.training.solvers and solve.testing.solvers, `"grasp"` means baseline
plus all variants for that split. You may instead list explicit method names
(e.g. `["grasp_fast", "grasp_thorough"]`) to run only those variants.
`evaluation.methods` expands `"grasp"` the same way and otherwise accepts explicit
names. Standard route plots, score/runtime boxplots, scatterplots, comparison
JSON, coverage and summary tables preserve each method separately. Exact remains
hidden only in the score boxplot, not in computations or runtime plots.

```bash
python run.py --stage solve
python run.py --stage evaluate
python run.py --stage plot_general_analytics
python run.py --stage plot_instances
```

Evaluation/plotting do not rerun GRASP. Each method has its own timeout outcome,
incumbent, runtime and parameter record in the normal per-instance solution JSON.
The usual timeout policy and time-limit retry rules apply. Adding/removing/changing
variants invalidates the shared solve configuration: rerun solve before downstream
stages. This can recompute other methods in that split as well. Do not expect old
standalone sweep results to satisfy the new saved-result schema.

### Use a variant for GAT training labels

Keep train.labels as `grasp` or `k_best_grasp`, and optionally add inside `train`:

```json
"grasp_method": "grasp_thorough"
```

The selected method must have been solved on the training inputs. Its saved routes,
k and tau are used for labels and dataset provenance. Default is baseline `grasp`;
variants are not silently pooled or selected by best score. Exact labels are unchanged.
Changing the label method requires rebuilding training data and retraining.
Standalone grasp_analysis/grasp_test/grasp_count retain their own existing experiment
settings; they are not automatically multiplied by the solve variants.

### Optional spatial features are integrated

The previously supplied optional-feature patch is already applied in this package;
do not apply it again. Toggle `train.model.features.neighbour_reward.enabled` and
`train.model.features.budget_slack.enabled` independently. Both default false.
Neighbour scales `[0.05,0.15,0.30]` are relative to map_size. Changing enabled
features/scales requires retraining. Checkpoint feature/schema compatibility checks
remain active. Use separate output directories to preserve baseline and enriched
models with identical n/Tmax/count names.

## Latest consolidated update: signed, unweighted chord distance

All previous source updates are integrated; no patch installers are required.
Chord distance is signed and normalized, with positive values above the chord,
negative below, and zero on it. Distance weighting and its API options are removed.
Per-instance and average plots label the distance axis `Signed chord distance`.
Remove `evaluation.pruning.elbow_weighting` from custom settings. Old settings
are accepted with a warning; weighting is discarded, and nested peak controls
are migrated in memory. Top-level peak controls take precedence.

Evaluation provenance is versioned as signed_unweighted_v1. After upgrading,
run `python run.py --stage evaluate`, then `python run.py --stage plot`.
No model retraining or baseline solving is needed solely for this update.
Retain your own settings, instances, models and output folders when upgrading.
The bundled settings are examples, not a copy of your local configuration.

Solution-route titles include saved runtime beside score. Scatterplots display
only GAT+Exact, retaining all method computations in JSON sidecars. Separate score
and runtime boxplots remain; Exact is hidden only from the score visualization.
The GRASP-variant plot-provenance fix is integrated. Optional node features,
parameter-named checkpoints and named solve-stage GRASP methods are retained.

Validation: 20 regression tests and focused signed-distance/plot-label checks
passed. Tests use small isolated fixtures, not experimental results. A full GAT
training/evaluation run was not performed.

## Independent evaluation instance selection (latest)

Evaluation now reads `evaluation.input`, NOT `solve.testing.input` or the last
solve manifest's testing inventory. Baseline solver results must already exist
under the configured output/results directory; evaluation does not run missing
baseline Exact/GRASP methods. GAT+Exact is still computed during evaluation.
Missing saved instance results, duplicate IDs, changed instance content (new-format
results), invalid routes and inconsistent saved solver snapshots raise errors.

Add an input key INSIDE your existing evaluation object, retaining methods/pruning:

```json
"input": {"mode": "grid", "n": [50], "tmax": [2.0]}
```

Grid mode searches generation.testing_directory recursively, or an optional
`directory` in this input object. Empty n/tmax lists mean no filter. If input is
omitted, evaluation uses an unfiltered grid in generation.testing_directory;
it does not inherit solve selection. Set input explicitly to avoid unintentionally
selecting unsolved files. Tmax is budget/map_size, not an absolute route budget.

Other choices:

```json
"input": {"mode": "folder", "directory": "instances/my_subset"}
```

```json
"input": {"mode": "files", "files": ["instances/testing/a.txt", "instances/testing/b.txt"]}
```

All paths use the existing project-root-relative convention. Filenames must have
unique stems. Selected files must match the saved instance path for evaluation;
copying a file to a different directory does not automatically relink results.

CLI overrides (do not modify solve inputs):

```bash
python run.py --stage evaluate --eval-n 50 --eval-tmax 2.0
python run.py --stage evaluate --eval-folder instances/my_subset
python run.py --stage evaluate --eval-files instances/testing/a.txt instances/testing/b.txt
```

`--eval-n` or `--eval-tmax` can also be supplied alone. Folder/files cannot be
combined with grid selectors. CLI selection replaces evaluation.input for that
invocation only. Existing --n/--tmax remain plot filters, and --model-* remain
checkpoint selectors. Evaluation selectors are separate from both.

Evaluation reuses saved baseline solver parameters and outcomes, not today's
solve settings or per-selection seed indices. `evaluation.methods: ["grasp"]`
expands to baseline plus named GRASP methods present in the selected saved results.
Explicit names such as grasp_fast select individual saved methods. No new baseline
solves are started if current solve variants or settings differ. Coverage reporting
continues to describe missing/timeout methods. Changing the runtime limit does not
retry saved baseline timeouts during evaluation; use solve to retry them.

New solve outputs include a content signature for the instance. Older outputs
remain usable with a warning: their routes/scores and saved parameter snapshots
are validated, but unchanged unvisited-node contents cannot be fully established
without a historical content signature. Rerun solve if you require that stronger
check. Evaluation does not fabricate a historical signature for legacy outputs.

GAT architecture/features/training-settings/dataset-provenance checks are unchanged.
GAT evaluation still needs its matching checkpoint and training artifacts/inventory.
Only testing-instance selection and baseline-result reuse are decoupled from solve.
Baseline-only evaluation can run without a solve manifest if its saved results exist.

The last evaluation selection is recorded in results/evaluation_inventory.json.
Global comparison/summary outputs are replaced by the latest selected evaluation;
per-instance results outside the selection remain on disk. Use separate output
folders if you need to preserve independent comparison reports.

Plotting still honours explicit plotting.input and --n/--tmax/--plot-folder.
If plotting.input is omitted, testing plots follow evaluation.input. For CLI-only
evaluation selections, repeat the matching plotting selector on a later plot command
(or save the selection in settings). Testing plots validate saved snapshots without
requiring current solve parameters or solve-manifest membership. Training plots
and training-label generation retain their existing strict solve checks.

Validation: 24 tests passed, including grid/folder/file selection, changed solve
settings, saved GRASP-variant discovery, no-manifest baseline evaluation, subset
plotting, changed-content detection, missing results and duplicate IDs. Tests use
tiny isolated instances, not experiment data. No full GAT training/evaluation run.

## Settings-based plot typography (latest)

The bundled settings/settings.json now explicitly selects evaluation n=[50],
tmax=[2.0] under evaluation.input. Change those lists to your intended evaluation
selection. This is independent of solve inputs. The integration settings also
include this example selection; adapt it when using your own integration data.

All standard plot stages read plotting.font_sizes (values in points):

```json
"font_sizes": {
  "default": 12,
  "title": 16,
  "axis_label": 14,
  "x_tick": 12,
  "y_tick": 12,
  "legend": 11,
  "node_label": 10
}
```

Place this inside plotting. Titles include route titles with score/runtime;
axis_label controls X/Y labels, x_tick/y_tick control ticks/categories, legend
controls legend entries/titles, and node_label controls node IDs on route plots.
Other annotations use default. The settings apply within standard run_plot stages
and are restored afterwards. Standalone direct calls to low-level chart functions
use Matplotlib's current style unless wrapped with plot_style.

To regenerate plots only: python run.py --stage plot. No retraining, solving or
reevaluation is needed for font changes. Evaluation selection changes may require
running evaluate first for newly selected instances. Preserve your own settings,
instances, models and output folders when upgrading. No patch installers required.
