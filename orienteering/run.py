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
    args = parser.parse_args()
    from orienteering.core.config import load_settings, STAGE_ORDER
    from orienteering.pipeline.runner import run_experiment
    path = args.settings
    plot_input = {'mode': 'folder', 'directory': args.plot_folder} if args.plot_folder is not None else {'mode': 'grid', 'n': args.n, 'tmax': args.tmax} if args.n is not None else None
    chosen = args.stage or load_settings(path)['experiment']['stages']
    if args.profile:
        profiler = cProfile.Profile()
        try:
            result = profiler.runcall(run_experiment, path, args.stage, plot_input, args.plot_split)
        finally:
            profiler.dump_stats(str(args.profile))
            profiler.print_stats(sort='cumulative')
    else:
        result = run_experiment(path, args.stage, plot_input, args.plot_split)
    print(json.dumps(result, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
