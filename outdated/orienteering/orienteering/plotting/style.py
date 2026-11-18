"""Settings-driven plot typography, scoped to each plotting stage."""
from contextvars import ContextVar
from functools import wraps
import math

DEFAULT_FONT_SIZES = {
    'default': 12, 'title': 16, 'axis_label': 14,
    'x_tick': 12, 'y_tick': 12, 'legend': 11, 'node_label': 10,
}
_NODE_SIZE = ContextVar('plot_node_label_size', default=10)


def font_sizes(settings):
    configured = settings.get('plotting', {}).get('font_sizes', {})
    if not isinstance(configured, dict) or set(configured) - set(DEFAULT_FONT_SIZES):
        raise ValueError('plotting.font_sizes contains unknown keys or is not an object.')
    sizes = {**DEFAULT_FONT_SIZES, **configured}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
           for v in sizes.values()):
        raise ValueError('All plotting.font_sizes values must be finite positive numbers (points).')
    return sizes


def node_label_size():
    return _NODE_SIZE.get()


def plot_style(function):
    @wraps(function)
    def wrapped(settings, *args, **kwargs):
        import matplotlib as mpl
        sizes = font_sizes(settings)
        parameters = {
            'font.size': sizes['default'], 'axes.titlesize': sizes['title'],
            'figure.titlesize': sizes['title'], 'axes.labelsize': sizes['axis_label'],
            'xtick.labelsize': sizes['x_tick'], 'ytick.labelsize': sizes['y_tick'],
            'legend.fontsize': sizes['legend'], 'legend.title_fontsize': sizes['legend'],
        }
        token = _NODE_SIZE.set(sizes['node_label'])
        try:
            with mpl.rc_context(parameters):
                return function(settings, *args, **kwargs)
        finally:
            _NODE_SIZE.reset(token)
    return wrapped
