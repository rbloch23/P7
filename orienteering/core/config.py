"""Trusted settings, stage order and resolved solver configuration."""
from __future__ import annotations
import copy
import json
from dataclasses import dataclass
from pathlib import Path
MAIN_DIRECTORY = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = MAIN_DIRECTORY / 'settings' / 'settings.json'

def configured_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else MAIN_DIRECTORY / path


def normalise(public):
    p = copy.deepcopy(public)
    solve = p['solve']
    train = p['train']
    evaluation = p['evaluation']
    # Migrate old settings without allowing distance weighting to remain active.
    pruning_options = evaluation.get('pruning', {})
    legacy = pruning_options.pop('elbow_weighting', None)
    if legacy is not None:
        import warnings
        warnings.warn('elbow_weighting has been removed; signed chord distance is always unweighted.',
                      UserWarning, stacklevel=2)
        if isinstance(legacy, dict):
            for key in ('peak_selection', 'min_peak_height_fraction', 'min_peak_prominence_fraction',
                        'min_left_peak_prominence_fraction', 'min_right_peak_prominence_fraction'):
                if key in legacy:
                    pruning_options.setdefault(key, legacy[key])

    if evaluation.get('grasp_variants') is not None:
        raise ValueError('Move evaluation.grasp_variants to named solve.grasp_variants entries; the old sweep is retired.')
    from orienteering.model.pruning_limit import validate_upper_bound
    evaluation['pruning']['upper_bound'] = validate_upper_bound(evaluation['pruning'].get('upper_bound'))
    plot = p.get('plotting', {'split': 'testing', 'input': {'mode': 'folder'}, 'bins': 20})
    output = p.get('output_directory', 'output')
    output = Path(output)
    paths = {k: str(output / v) for k, v in {
        'scenario_manifest': 'scenario_manifest.json',
        'dataset': 'training_dataset.json',
        'model': 'models/gat_model.pt',
        'metadata': 'models/training_metadata.json',
        'results': 'results',
        'plots': 'plots',
    }.items()}
    return {
        '_public': p,
        'experiment': p.get('experiment', {'stages': ['all']}),
        'scenario': {'map_size': p['map_size']},
        'grasp': solve.get('grasp', {}),
        'exact_solver': solve.get('exact', {'subtour_constraints': 'lazy_sec'}),
        'solver_time_limit_seconds': solve.get('time_limit_seconds'),
        'timeout_policy': solve.get('timeout_policy', 'exclude'),
        'solver_selection': {
                                'training_source': train.get('labels', 'k_best_grasp'),
                                'solve': {s: solve[s].get('solvers', ['grasp']) for s in ('training', 'testing')},
                                'evaluation': evaluation.get('methods', ['grasp']),
                            },
        'gat': train.get('model', {}),
        'keep_training_dataset': train.get('keep_dataset', True),
        'pruning': evaluation.get('pruning', {'method': 'percentage', 'k': 0}),
        'plotting': plot,
        'grasp_analysis': p.get(
                              'analysis',
                              {'iterations': [50, 100], 'k_values': [1], 'split': 'training'},
                          ),
        'paths': paths,
    }

def load_settings(settings_path=DEFAULT_SETTINGS_PATH):
    public = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    return normalise(public)

@dataclass(frozen=True)
class GraspConfig:
    iterations: int
    alpha: float
    k: int
    seed: int
    tau: float = 50.0

    @classmethod
    def parse(cls, raw):
        """Build the GRASP parameters from trusted settings."""
        return cls(raw["iterations"], raw["alpha"], raw["k"], raw["seed"], raw.get("tau", 50.0))


PLOT_STAGES = ('plot_instances', 'plot_instance_analytics', 'plot_general_analytics')
STAGE_ORDER = ('scenarios', 'solve', 'grasp_analysis', 'grasp_test', 'grasp_count', 'train', 'evaluate') + PLOT_STAGES + ('plot_elbow_no_peaks', 'plot_nodes_per_tmax', 'pruning_scatter')
DEFAULT_ALL_STAGES = ('scenarios', 'solve', 'train', 'evaluate')

AVAILABLE_SOLVERS = {'exact', 'grasp'}
AVAILABLE_SUBTOUR_CONSTRAINTS = {'mtz', 'lazy_sec'}


def _configured_solvers(settings: dict, split_name: str) -> list[str]:
    """Return and validate the solvers selected for one scenario split."""
    solve_settings = settings['solver_selection'].get('solve', {})
    selected = solve_settings.get(split_name, ['exact', 'grasp'])
    from orienteering.solvers.methods import expand_methods
    return expand_methods(selected, settings, split_name)

def _grasp_settings(settings, split_name):
    from dataclasses import asdict
    raw = {'iterations': 100, 'alpha': 0.2, 'k': 10, 'seed': 42, 'tau': 50.0}
    supplied = settings.get('grasp', {})
    raw.update({k: v for k, v in supplied.items() if k not in {'training', 'testing'}})
    raw.update(supplied.get(split_name, {}))
    return asdict(GraspConfig.parse(raw))
