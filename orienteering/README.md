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
