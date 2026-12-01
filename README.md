# Orienteering: independent folder workflow

This source-only version uses ordinary instance text files, saved solution JSON,
model checkpoints and output folders. There is no artifact registry or database.
Settings are in the single ordered file settings/settings.json.

## Install

Python 3.10+; run from the folder containing run.py:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-exact.txt
python run.py --help
```

Training/inference require PyTorch. Exact/GAT+Exact require Gurobi and a working
licence. Back up your own instances, outputs and settings before upgrading.

## Independent folder selections

Every stage selects its own instances. For example, inside train:

```json
"input": {"mode":"folder","directory":"instances/training/my_subset"},
"results_directory": "output/shared_solutions/training"
```

The same keys are available inside evaluation and plotting, and inside each of
solve.training and solve.testing. Input folders are searched recursively for .txt
files. Result folders are searched recursively for matching filename stems and
.json results. a.txt matches a.json. Moving an instance into a subset folder is
allowed; renaming its stem requires renaming its result JSON consistently.

Missing results and ambiguous duplicate result filenames fail clearly. Input
filenames must have unique stems in a selection. A matching filename alone is not
trusted: saved full instance data (or its content signature) and routes/scores are
validated. Changed coordinates, rewards, endpoints or budget are rejected.

results_directory=null derives the usual <output_directory>/results/<split>
folder. An explicit directory is the directory containing the actual JSON files
(or subdirectories), NOT a parent that should have another split appended. If
plotting split=both with one explicit result directory, that directory must contain
unambiguous rows for both selections; otherwise use null or plot splits separately.
Paths are project-root-relative unless absolute.

Explicit-file selection also remains supported:

```json
"input":{"mode":"files","files":["instances/testing/a.txt","instances/testing/b.txt"]}
```

All non-generation stages select instances only through folder/file paths. Grid
mode and n/tmax filters in input objects are rejected, rather than ignored. Remove
old input.n/input.tmax keys when upgrading. Generation still uses its own node_counts
and tmax_ratios settings. Numeric values remain in filenames and plot grouping as
descriptive metadata; they no longer select an existing dataset or checkpoint.

## Relaxed reuse: what changed

Saved solver seed, alpha, iterations, k, time limit and solver list are descriptive
metadata. They are NOT required to match current settings for reuse or training.
Changing selection order, subset, current solver settings or instance folder path
does not invalidate a valid saved result. Historical seeds are never relabelled.
New solves still use the original per-selection seed-offset convention; this does
not affect reuse of already saved solutions.

Checks retained: instance-content match, feasible routes, correct recorded scores,
required label availability, unique filenames and model feature/weight compatibility.
Model inference constructs architecture and preprocessing from checkpoint metadata,
not today's training hyperparameters or training selection. Plotting reads saved
evaluation data/recipe without loading a model or comparing today's pruning settings.

Keep training/testing data separate yourself. This simple filesystem version does
not provide content-based train/test leakage auditing or immutable experiment history.

## Solve: explicit existing-result policy

Inside solve:

```json
"existing_results":"skip"
```

- skip (default): reuse valid existing method results/outcomes regardless of current
  solver settings. Missing selected methods are computed. Recorded timeouts and
  failures are also reused; there is no automatic time-limit retry.
- retry_timeouts: like skip, but every method whose saved outcome timed out is
  solved again (other results are reused). Use this to rerun Exact on timed-out
  instances so its Gurobi ObjBound is recorded. A new attempt clears derived
  GAT/evaluation fields, so rerun evaluate afterwards.
- error: stop if an instance result file already exists.
- overwrite: recompute selected methods and replace those method results. Other
  saved baseline methods remain; derived GAT/evaluation fields are cleared.

Changed instance contents are rejected even with overwrite: remove/archive the
mismatching result or choose another results directory first. Overwrite is an
explicit consequential choice, not a way to bypass correctness validation.

```bash
python run.py --stage solve
```

The bundled configuration retains seed=1, standard GRASP for training, and standard
plus grasp_fast (iterations=50) for testing. Exact remains available. Changing the
seed alone does not recompute existing solutions under skip.

## Train on any saved subset

```bash
python run.py --stage train
```

Set train.input and train.results_directory. The dataset is built from those files,
not the latest solve selection or manifest. train.grasp_method defaults to grasp;
a saved named variant can be used without configuring it in today's solve settings.
train.labels supports exact, grasp and k_best_grasp. label_k and label_tau belong
to training, independent of the solver's current k/tau. Single-route labels use
one route. k_best_grasp uses available saved routes up to label_k.

train.timeout_policy is exclude (default) or keep_incumbent. A timeout incumbent is
not promoted to proven optimality. No eligible labels raises an error. Training
still requires its usual dependencies and enough data for its validation split.
Optional neighbour_reward/budget_slack feature toggles remain under train.model.
Changing model/features requires training, not baseline solving.

Model filenames retain n/Tmax/count selection. Repeated training of the same
combination can overwrite the model; use a new output_directory to preserve it.

## Evaluate without changing or recomputing baselines

```bash
python run.py --stage evaluate
python run.py --stage evaluate --eval-folder instances/testing/my_subset
python run.py --stage evaluate --eval-files instances/testing/a.txt instances/testing/b.txt
```

Set evaluation.input and evaluation.results_directory to select saved baselines.
Current solve settings do not control their eligibility. Missing method coverage
and timeout outcomes are reported; no missing baseline is silently solved.
GAT+Exact still runs during evaluation when selected.

To preserve shared baselines and keep a separate evaluation run:

```json
"results_directory":"output/shared_solutions/testing",
"output_directory":"output/evaluations/model01_cap50_run01"
```

Both keys are inside evaluation. output_directory=null keeps the original in-place
behaviour: evaluation updates the selected saved JSON files and the normal reports.
An explicit output_directory writes per-instance evaluated JSON and reports there,
leaving the input solution JSON unchanged. Choose a NEW folder name to preserve a
previous evaluation; rerunning into the same folder overwrites that run's files.
This is not an automatic timestamp/versioning system.

## Plot any saved evaluation folder

Inside plotting:

```json
"input":{"mode":"folder","directory":"instances/testing/my_subset"},
"results_directory":"output/evaluations/model01_cap50_run01"
```

```bash
python run.py --stage plot_instances
python run.py --stage plot_instance_analytics
python run.py --stage plot_general_analytics
python run.py --stage pruning_scatter
```

The saved evaluation recipe drives pruning diagnostics. A current checkpoint is
not required. Mixing saved evaluation recipes in one diagnostic selection raises
an error: choose one evaluation folder. Older rows without a saved recipe can be
plotted, but diagnostic reconstruction then uses current peak settings.

Font sizes are configurable under plotting.font_sizes. Route titles retain runtime
beside score; scatterplots show GAT+Exact only. Score/runtime boxplots are separate.
`pruning_scatter` writes one point per completed instance: x is the number of
pruned nodes on the proven-optimal Exact route, and y is the number of pruned
nodes outside that route. Instances with any recorded solver timeout, or without
a proven-optimal Exact result, are excluded; no plot is written if none qualify.
Overlapping observations share one dot, labeled with their count.
The stage also writes `pruning_scatter_table.tex` beside each plot, listing each
instance's non-optimal, optimal, and total pruned-node counts, followed by
minimum, quartile, median, maximum, and mean summary rows.
Instance rows in the pruning, score, and runtime tables use compact labels of the
form `N=50, tmax=200, ID=0037`.
Running `plot_general_analytics` also saves `comparison_tables.tex` beside each
runtime boxplot, with longtable output for runtimes and score deviations. The LaTeX
fragment requires `\usepackage{longtable}`; its table cells and summary rows include
available observations only, and missing values are shown as `--`.
## Timed-out instances in comparison plots
Score/runtime boxplots, the gap/runtime scatterplot and comparison_tables.tex are
written into two subfolders of each tmax_*/n_* plot folder:
```text
completed/   instances where no solver timed out (unchanged: gap to saved Exact)
timed_out/   instances where any solver timed out
```
In timed_out/, every solver's best result at the limit is used (timeout_policy can
stay exclude; plotting reads the saved incumbents). Gaps are measured against
Gurobi's ObjBound from the full-instance Exact run, or Exact's proven-optimal score
when only another solver timed out. This is an upper limit on the true optimality
gap. All four solvers, including Exact, appear in the score boxplot and the gap
table. Timed-out runtimes sit at the time limit (dashed line, red crosses) and are
lower bounds; table cells for timed-out solvers carry a dagger. In the scatterplot,
points where Exact timed out are marked: their runtime improvement is a lower bound.
If Exact or pexact times out with no solution, the source->sink route (score 0) is
saved as a trivial fallback incumbent; it is never used as a training label.
Timed-out instances without a stored bound (results solved before this change) are
omitted and listed in the sidecar JSON; rerun solve with retry_timeouts, then evaluate.
Use a different top-level output_directory to preserve a different plot/model run;
explicit results directories can continue pointing to shared saved solutions.

## Pruning cap retained

Inside evaluation.pruning:

```json
"upper_bound":{"enabled":true,"mode":"percentage","value":50.0}
```

Maximum removals=floor(N*value/100). Or mode=nodes_per_tmax with value=1.0:
maximum removals=floor(value*N/r), r=budget/map_size. N is original total nodes;
endpoints are always retained. The cap never forces additional pruning and applies
to percentage, threshold and elbow proposals. Set enabled=false to disable it.
Annotated plots distinguish the proposed threshold, cap and actual removal count.
Chord distance remains signed, normalized and unweighted.

## Practical output layout

```text
output/
  shared_solutions/training/
  shared_solutions/testing/
  evaluations/model01_cap50_run01/
  evaluations/model01_ratio_run01/
  model_and_plot_run01/
```

Choose explicit shared results directories per stage, a new evaluation output
folder per comparison, and a new top-level output_directory per model/plot run.
Keep a copy of the settings with each experiment. No hash-named artifact types,
SQLite index, importer or artifact management workflow is introduced.

## Tests and limitations

```bash
python -m unittest discover -s tests -v
```

Tests use tiny isolated fixtures, including real GRASP solves, actual CLI
solve/evaluate/plot execution, settings changes, moved subset folders, overwrite
policies, missing/duplicate results, content/route validation and dataset creation.
Training-stage orchestration is tested with a mocked trainer. Full PyTorch model
training and licensed Exact/GAT+Exact execution were not performed in the packaging
environment. This version does not automatically read the abandoned artifact-store
layout; preserve those outputs separately.

## Model selection: file path only

Set evaluation.model_path to the exact .pt file:

```json
"model_path":"output/experiment/models/gat_n_50_tmax_2_train_250.pt"
```

Then run `python run.py --stage evaluate`. Relative paths resolve from the project
root; absolute paths work too. A missing, empty or null model_path fails clearly
when GAT+Exact is requested. There is no n/Tmax/count model selector or automatic
active-model fallback. train.checkpoint is no longer used. Baseline-only evaluation
and plotting do not require a model file. Checkpoint filenames can still describe
training n/Tmax/count; the path alone chooses the file.

## Command-line selection rules

Only scenario generation accepts numeric n/Tmax overrides:

```bash
python run.py --stage scenarios --n 50 100 --tmax 2.0 2.5
```

Overrides apply to generation only for that invocation; they do not rewrite JSON.
Use exactly `--stage scenarios` with these flags. Combining them with solve, train,
evaluate, analysis, plot, all, or a mixed stage list raises an error before work.
Without overrides, generation.node_counts and generation.tmax_ratios are used.

All other stages use configured paths. These path overrides remain available:

```bash
python run.py --stage evaluate --eval-folder instances/testing/my_subset
python run.py --stage evaluate --eval-files instances/testing/a.txt instances/testing/b.txt
python run.py --stage plot --plot-folder instances/testing/my_subset
```

Removed flags: --eval-n, --eval-tmax, --model-n, --model-tmax and
--model-training-count. --n/--tmax no longer filter plots. To plot a particular
n/Tmax group, point plotting.input.directory or --plot-folder at its actual folder.
Solve and train use their respective settings input paths; no numeric CLI selector
is available. --plot-split remains available for choosing training/testing/both.

All prior mathematical behaviour, seed1, GRASP Fast iterations=50, pruning caps,
font settings, relaxed saved-result reuse and correctness checks are retained.

## Multiple instance folders

All input selections (solve.training, solve.testing, train, evaluation, plotting,
and analysis) now accept folders mode:

```json
"input": {
  "mode": "folders",
  "directories": [
    "instances/testing/group_a",
    "instances/testing/group_c"
  ]
}
```

Each folder is searched recursively for .txt instances. Paths resolve from the
project root unless absolute. Repeated paths and overlapping parent/child folders
are deduplicated by resolved file path. Different files with the same filename
stem are rejected with both paths shown; rename instances/results consistently.
All listed directories must exist. The list must be nonempty.

CLI path overrides also support multiple folders:

```bash
python run.py --stage evaluate --eval-folders instances/testing/group_a instances/testing/group_c
python run.py --stage plot --plot-folders instances/testing/group_a instances/testing/group_c
```

The singular folder, plural folders and explicit files overrides are mutually
exclusive within a stage. Quote paths containing spaces. Solve and train use their
own settings input objects. Results lookup still uses the stage's single
results_directory recursively; this change combines instance folders, not result
stores. Numeric n/Tmax selection remains restricted to scenarios. Existing reuse,
pruning caps, model-path selection and plotting behaviour are unchanged.
