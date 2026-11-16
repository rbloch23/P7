"""Project-root-relative entry point: python run.py --stage solve."""
from __future__ import annotations
import argparse
import cProfile
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, default=ROOT / 'settings/settings.json')
    from orienteering.core.config import STAGE_ORDER
    parser.add_argument(
        '--stage',
        action='append',
        choices=(*STAGE_ORDER, 'all', 'plot'),
        help='Repeat for explicit stages. all runs scenarios/solve/train/evaluate, never plots.',
    )
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument(
        '--plot-folder',
        type=str,
        help='Recursively select an instance folder for plot_* stages.',
    )
    selectors.add_argument(
        '--n',
        type=int,
        nargs='+',
        help='Select node counts for plot_* stages; combine with --tmax.',
    )
    parser.add_argument(
        '--tmax',
        type=float,
        nargs='+',
        help='Select Tmax ratios for plot_* stages; combine with --n.',
    )
    parser.add_argument('--plot-split', choices=('training', 'testing', 'both'), help='Override plotting.split.')
    parser.add_argument('--profile', type=Path, help='Write cProfile stats for the selected stages.')
    parser.add_argument('--model-n', type=int, nargs='+', help='Node counts used to train the saved model.')
    parser.add_argument('--model-tmax', type=float, nargs='+', help='Tmax ratios used to train the saved model.')
    parser.add_argument('--model-training-count', type=int, help='Eligible training instances before validation split.')
    parser.add_argument('--grasp-alphas', type=float, nargs='+', help='GRASP evaluation alpha grid, e.g. 0.1 0.2 0.5.')
    parser.add_argument('--grasp-iterations', type=int, nargs='+', help='GRASP evaluation iteration grid, e.g. 100 400 1000.')
    args = parser.parse_args()
    if (args.grasp_alphas is None) != (args.grasp_iterations is None):
        parser.error('--grasp-alphas and --grasp-iterations must be supplied together.')
    grasp_variants = ({'alphas': args.grasp_alphas, 'iterations': args.grasp_iterations}
                      if args.grasp_alphas is not None else None)
    if grasp_variants is not None:
        from orienteering.analysis.grasp_variants import variants_from_config
        try:
            variants_from_config(grasp_variants)
        except ValueError as error:
            parser.error(str(error))
    supplied = (args.model_n is not None, args.model_tmax is not None,
                args.model_training_count is not None)
    if any(supplied) and not all(supplied):
        parser.error('--model-n, --model-tmax and --model-training-count must be supplied together.')
    model_selection = ({'n': args.model_n, 'tmax': args.model_tmax,
                        'training_count': args.model_training_count} if all(supplied) else None)
    if model_selection is not None:
        from orienteering.model.checkpoints import canonical_selection
        try:
            model_selection = canonical_selection(model_selection)
        except (ValueError, TypeError, OverflowError) as error:
            parser.error(str(error))
    from orienteering.core.config import load_settings, STAGE_ORDER
    from orienteering.pipeline.runner import run_experiment
    path = args.settings
    plot_input = {'mode': 'folder', 'directory': args.plot_folder} if args.plot_folder is not None else {'mode': 'grid', 'n': args.n, 'tmax': args.tmax} if args.n is not None else None
    chosen = args.stage or load_settings(path)['experiment']['stages']
    if args.profile:
        profiler = cProfile.Profile()
        try:
            result = profiler.runcall(run_experiment, path, args.stage, plot_input, args.plot_split, model_selection, grasp_variants)
        finally:
            profiler.dump_stats(str(args.profile))
            profiler.print_stats(sort='cumulative')
    else:
        result = run_experiment(path, args.stage, plot_input, args.plot_split, model_selection, grasp_variants)
    print(json.dumps(result, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
