"""Project-relative artifact paths; external absolute paths remain external."""
from pathlib import Path

def project_root():
    from orienteering.core import config
    return config.MAIN_DIRECTORY.resolve()

def resolve_path(value):
    text = str(value)
    path = Path(text).expanduser()
    return path if path.is_absolute() else project_root() / path

def stored_path(value):
    path = resolve_path(value).resolve()
    try:
        return path.relative_to(project_root()).as_posix()
    except ValueError:
        return str(path)

def same_path(left, right):
    return resolve_path(left).resolve() == resolve_path(right).resolve()

def portable_value(value):
    """Normalize explicit artifact path fields, not arbitrary strings or hashes."""
    if isinstance(value, list):
        return [portable_value(item) for item in value]
    if isinstance(value, dict):
        return {key: stored_path(item) if key in {'path', 'instance_file'} and isinstance(item, str) else portable_value(item) for key, item in value.items()}
    return value

def content_input_spec(spec):
    # Actual selected IDs and byte hashes are captured separately. A directory
    # location is not a training hyperparameter and must not invalidate labels.
    return {key: value for key, value in spec.items() if key != 'directory'}


def scenario_group(instance, map_size):
    """One plot directory per actual budget/map_size ratio and node count."""
    import math
    ratio = instance.budget / map_size
    return Path('tmax_' + format(ratio, '.12g')) / ('n_' + str(len(instance.vertices)))
