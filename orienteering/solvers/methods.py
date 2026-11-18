"""Named GRASP configurations shared by solve, evaluation, labels and plots."""
import math
import re
from dataclasses import asdict


def is_grasp(method):
    return method == 'grasp' or method.startswith('grasp_')


def grasp_methods(settings, split):
    from orienteering.core.config import _grasp_settings, GraspConfig
    base = _grasp_settings(settings, split)
    variants = settings['_public']['solve'].get('grasp_variants', [])
    if isinstance(variants, dict):
        variants = variants.get(split, [])
    if variants is None:
        variants = []
    if not isinstance(variants, list):
        raise ValueError('solve.grasp_variants must be a list or split-to-list object.')
    methods = {'grasp': base}
    for variant in variants:
        if not isinstance(variant, dict) or set(variant) - {'name','alpha','iterations','seed','k','tau'}:
            raise ValueError('Each GRASP variant needs name and optional alpha/iterations/seed/k/tau.')
        name = variant.get('name', '')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
            raise ValueError('GRASP variant names must be nonempty filename-safe identifiers.')
        method = 'grasp_' + name
        if method in methods:
            raise ValueError('Duplicate GRASP variant: ' + name)
        parameters = {**base, **{k:v for k,v in variant.items() if k != 'name'}}
        if any(isinstance(parameters[k], bool) or not isinstance(parameters[k], int) or parameters[k] <= 0
               for k in ('iterations','k')):
            raise ValueError('GRASP iterations and k must be positive integers.')
        if isinstance(parameters['seed'], bool) or not isinstance(parameters['seed'], int):
            raise ValueError('GRASP seed must be an integer.')
        for key in ('alpha','tau'):
            value = parameters[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError('GRASP alpha/tau must be finite numbers.')
        if not 0 <= parameters['alpha'] <= 1 or parameters['tau'] <= 0:
            raise ValueError('GRASP alpha must be in [0,1] and tau must be positive.')
        methods[method] = asdict(GraspConfig.parse(parameters))
    return methods


def expand_methods(selected, settings, split):
    available = grasp_methods(settings, split)
    expanded = []
    for method in selected:
        if method == 'grasp':
            expanded.extend(available)
        elif is_grasp(method) and method not in available:
            raise ValueError('Unknown GRASP method for ' + split + ': ' + method)
        else:
            expanded.append(method)
    return list(dict.fromkeys(expanded))


def label_method(settings):
    method = settings['_public']['train'].get('grasp_method','grasp')
    if method not in grasp_methods(settings,'training'):
        raise ValueError('train.grasp_method is not a configured training GRASP method: ' + str(method))
    return method
