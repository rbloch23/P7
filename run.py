"""Run a stage with path-based inputs; n/Tmax overrides apply only to scenarios."""
from __future__ import annotations
import argparse
import cProfile
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    from orienteering.core.config import STAGE_ORDER, load_settings
    from orienteering.pipeline.runner import run_experiment

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--settings', type=Path, default=ROOT/'settings/settings.json')
    parser.add_argument('--stage', action='append', choices=(*STAGE_ORDER, 'all', 'plot'))
    parser.add_argument('--n', type=int, nargs='+', help='Generated node counts; scenarios stage only.')
    parser.add_argument('--tmax', type=float, nargs='+', help='Generated Tmax ratios; scenarios stage only.')
    plot_selection = parser.add_mutually_exclusive_group()
    plot_selection.add_argument('--plot-folder', help='Instance folder for plot or GRASP-analysis stages.')
    plot_selection.add_argument('--plot-folders', nargs='+', help='Multiple instance folders for plot or GRASP-analysis stages.')
    parser.add_argument('--plot-split', choices=('training', 'testing', 'both'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--eval-folder', help='Evaluation instance folder.')
    selection.add_argument('--eval-folders', nargs='+', help='Multiple evaluation instance folders.')
    selection.add_argument('--eval-files', nargs='+', help='Explicit evaluation instance paths.')
    parser.add_argument('--profile', type=Path, help='Write execution profile statistics.')
    args = parser.parse_args()

    stages = args.stage or load_settings(args.settings)['experiment']['stages']
    if args.n is not None or args.tmax is not None:
        if stages != ['scenarios']:
            parser.error('--n and --tmax are supported only with --stage scenarios, not all or other stages.')
        if args.n is not None and any(n < 2 for n in args.n):
            parser.error('--n values must be integers of at least 2.')
        if args.tmax is not None and any(not math.isfinite(t) or t <= 0 for t in args.tmax):
            parser.error('--tmax values must be positive finite numbers.')
    folder_selection_stages = {'grasp_analysis', 'grasp_test', 'grasp_count', 'pruning_scatter'}
    if (args.plot_folder or args.plot_folders) and not all(
        stage == 'plot' or stage.startswith('plot_') or stage in folder_selection_stages
        for stage in stages
    ):
        parser.error('--plot-folder requires plotting or GRASP-analysis stages only.')
    if (args.eval_folder or args.eval_folders or args.eval_files) and stages != ['evaluate']:
        parser.error('--eval-folder/--eval-files require --stage evaluate only.')

    plot_input = {'mode':'folder', 'directory':args.plot_folder} if args.plot_folder else None
    if args.plot_folders:
        plot_input = {'mode':'folders', 'directories':args.plot_folders}
    evaluation_input = None
    if args.eval_folder:
        evaluation_input = {'mode':'folder', 'directory':args.eval_folder}
    elif args.eval_folders:
        evaluation_input = {'mode':'folders', 'directories':args.eval_folders}
    elif args.eval_files:
        evaluation_input = {'mode':'files', 'files':args.eval_files}
    generation = {key:value for key,value in {'node_counts':args.n,'tmax_ratios':args.tmax}.items()
                  if value is not None}
    kwargs = dict(stages=args.stage, plot_input=plot_input, plot_split=args.plot_split,
                  evaluation_input=evaluation_input, generation_overrides=generation or None)
    if args.profile:
        profiler = cProfile.Profile()
        try:
            result = profiler.runcall(run_experiment, args.settings, **kwargs)
        finally:
            profiler.dump_stats(str(args.profile))
    else:
        result = run_experiment(args.settings, **kwargs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
