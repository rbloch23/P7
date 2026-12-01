"""Timed-out instance plotting, ObjBound references, retry policy and fallbacks.

Tiny hand-written fixtures only; they are not experimental results.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')

from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import Instance, load_input
from orienteering.pipeline.files import signature
from orienteering.plotting import timeouts

TEXT = '200\n0 0 0\n1 1 10\n2 0 0\n'
INSTANCE = Instance(vertices={1: (0., 0.), 2: (1., 1.), 3: (2., 0.)},
                    scores={1: 0., 2: 10., 3: 0.}, source=1, sink=3, budget=200.)
FULL, EMPTY = [1, 2, 3], [1, 3]


def result(route, runtime, **extra):
    return {'route': route, 'score': 10. if route == FULL else 0., 'runtime': runtime,
            'length': 1., 'remaining_budget': 199., 'status': 'completed', **extra}


def completed(runtime):
    return {'status': 'completed', 'timed_out': False, 'has_incumbent': True, 'runtime': runtime}


def timed_out(incumbent, runtime, **extra):
    return {'status': 'time_limit', 'timed_out': True, 'has_incumbent': incumbent is not None,
            'runtime': runtime, **({'incumbent': incumbent} if incumbent else {}), **extra}


def row(iid, exact_timeout, bound=12.5):
    base = {'instance_id': iid, 'content_signature': signature(INSTANCE),
            'solver_parameters': {m: {'time_limit': 180} for m in ('exact', 'grasp', 'grasp_fast')},
            'grasp': result(FULL, 2.), 'grasp_fast': result(FULL, 1.)}
    outcomes = {'grasp': completed(2.), 'grasp_fast': completed(1.)}
    if exact_timeout:
        incumbent = result(FULL, 180.2, status='time_limit', timed_out=True)
        extra = {}
        if bound is not None:
            incumbent['objective_bound'] = bound
            extra['objective_bound'] = bound
        outcomes['exact'] = timed_out(incumbent, 180.2, **extra)
        gat = result(EMPTY, 180.5, status='time_limit', timed_out=True, trivial_fallback=True,
                     runtime_includes_pruning=True)
        evaluation = {**outcomes, 'gat_exact': timed_out(gat, 180.5, trivial_fallback=True)}
    else:
        base['exact'] = result(FULL, 5., status='optimal', optimal=True)
        outcomes['exact'] = completed(5.)
        base['gat_exact'] = result(FULL, 1.5, runtime_includes_pruning=True)
        evaluation = {**outcomes, 'gat_exact': completed(1.5)}
    return {**base, 'solver_outcomes': outcomes, 'evaluation_outcomes': evaluation}


class TimeoutReferenceTests(unittest.TestCase):
    def test_reference_uses_objbound_or_optimal_score(self):
        self.assertEqual(timeouts.score_reference(row('a', True)), (12.5, 'gurobi_objbound'))
        self.assertEqual(timeouts.score_reference(row('b', False)), (10., 'exact_proven_optimal'))
        self.assertEqual(timeouts.score_reference(row('c', True, bound=None)), (None, 'objbound_unavailable'))

    def test_incumbents_are_included_and_flagged(self):
        results = timeouts.comparison_results(row('a', True))
        self.assertEqual(set(results), {'exact', 'gat_exact', 'grasp', 'grasp_fast'})
        self.assertTrue(results['exact'][1] and results['gat_exact'][1])
        self.assertFalse(results['grasp'][1])
        self.assertTrue(timeouts.any_timed_out(row('a', True)))
        self.assertFalse(timeouts.any_timed_out(row('b', False)))

    def test_comparison_gaps_runtimes_and_dropped(self):
        comparison = timeouts.build_timeout_comparison('t', [('a', row('a', True)), ('c', row('c', True, None))])
        self.assertEqual(comparison['dropped_instances'], [{'instance_id': 'c', 'reason': 'objbound_unavailable'}])
        methods = comparison['instances'][0]['methods']
        self.assertAlmostEqual(methods['exact']['gap_percent'], 20.)
        self.assertAlmostEqual(methods['grasp']['gap_percent'], 20.)
        self.assertAlmostEqual(methods['gat_exact']['gap_percent'], 100.)
        self.assertEqual(methods['exact']['runtime'], 180.2)
        self.assertTrue(methods['gat_exact']['trivial_fallback'])
        self.assertEqual(comparison['instances'][0]['time_limits'], [180.])


class TimeoutPlotTests(unittest.TestCase):
    def test_completed_and_timed_out_folders_and_tables(self):
        from orienteering.plotting.commands import _render_plot_type
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            inputs, results = temp / 'inputs', temp / 'results'
            inputs.mkdir(); results.mkdir()
            for iid, data in (('a', row('a', True)), ('b', row('b', False)), ('c', row('c', True, None))):
                (inputs / (iid + '.txt')).write_text(TEXT)
                (results / (iid + '.json')).write_text(json.dumps(data))
            s = load_settings(DEFAULT_SETTINGS_PATH)
            s['plotting'].update(split='testing')
            s['_public']['plotting'].update(input={'mode': 'folder', 'directory': str(inputs)},
                                            results_directory=str(results))
            s['plotting']['input'] = s['_public']['plotting']['input']
            paths = []
            for kind in ('plot_score_boxplot', 'plot_runtime_boxplot', 'plot_gap_runtime_scatter'):
                paths += _render_plot_type(s, kind, None, results, temp / 'plots')
            names = {(p.parent.name, p.name) for p in paths}
            for subset in ('completed', 'timed_out'):
                for name in ('score_boxplot.png', 'runtime_boxplot.png', 'gap_runtime_scatter.png',
                             'comparison_tables.tex'):
                    self.assertIn((subset, name), names)
            group = next(p.parent.parent for p in paths if p.parent.name == 'timed_out')
            selection = json.loads((group / 'timed_out' / 'score_boxplot.png.selection.json').read_text())
            self.assertEqual(selection['instance_ids'], ['a'])
            self.assertEqual(selection['dropped_instances'][0]['instance_id'], 'c')
            self.assertEqual(json.loads((group / 'completed' / 'score_boxplot.png.selection.json')
                                        .read_text())['instance_ids'], ['b'])
            score = json.loads((group / 'timed_out' / 'score_boxplot.png.comparison.json').read_text())
            self.assertIn('exact', score['displayed_methods'])
            runtime = json.loads((group / 'timed_out' / 'runtime_boxplot.png.comparison.json').read_text())
            self.assertEqual(runtime['time_limits_seconds'], [180.])
            self.assertEqual(runtime['methods']['exact']['timed_out_values'], [180.2])
            scatter = json.loads((group / 'timed_out' / 'gap_runtime_scatter.png.comparison.json').read_text())
            self.assertTrue(scatter['observations'][0]['improvement_is_lower_bound'])
            tex = (group / 'timed_out' / 'comparison_tables.tex').read_text()
            self.assertIn(r'Instance & exact & pexact & GRASP & GRASP\_fast \\', tex)
            self.assertIn(r'N=3, tmax=200, ID=a & 180.200$^\dagger$ & 180.500$^\dagger$ & 2.000 & 1.000 \\', tex)
            self.assertIn(r'N=3, tmax=200, ID=a & 20.000$^\dagger$ & 100.000$^\dagger$ & 20.000 & 20.000 \\', tex)
            self.assertIn('Omitted (no valid bound): c', tex)
            completed_tex = (group / 'completed' / 'comparison_tables.tex').read_text()
            self.assertNotIn(r'\dagger', completed_tex)
            self.assertIn(r'N=3, tmax=200, ID=b & 5.000 & 1.500 & 2.000 & 1.000 \\', completed_tex)


class SolveAndEvaluateFallbackTests(unittest.TestCase):
    def test_pexact_without_solution_uses_trivial_route_and_hides_pruned_bound(self):
        from orienteering.pipeline.evaluation import evaluate_gat_exact
        probabilities = {1: .9, 2: .9, 3: .9}
        with patch('orienteering.pipeline.evaluation.predict_relevance', return_value=probabilities), \
             patch('orienteering.pipeline.evaluation.solve_instance_exact',
                   side_effect=SolverTimeLimitExceeded(1., None, 99.)):
            with self.assertRaises(SolverTimeLimitExceeded) as caught:
                evaluate_gat_exact(INSTANCE, object(), 0, 100.)
        incumbent = caught.exception.incumbent
        self.assertEqual(incumbent['route'], EMPTY)
        self.assertTrue(incumbent['trivial_fallback'])
        self.assertIsNone(caught.exception.objective_bound)

    def test_retry_timeouts_reruns_only_timed_out_methods(self):
        from orienteering.pipeline.runner import _solve_scenarios
        from orienteering.solvers.grasp import solve_instance_grasp
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / 'a.txt').write_text(TEXT)
            s = load_settings(DEFAULT_SETTINGS_PATH)
            s['grasp'] = {'iterations': 1, 'alpha': .2, 'seed': 1, 'k': 1, 'tau': 50.}
            s['_public']['solve']['grasp_variants'] = [{'name': 'fast', 'iterations': 2}]
            s['solver_selection']['solve']['testing'] = ['grasp']
            s['solver_time_limit_seconds'] = None
            s['_public']['solve']['testing'].update(input={'mode': 'folder', 'directory': str(temp)},
                                                    results_directory=str(temp / 'res'))
            records, scenarios = load_input(s, 'solve', 'testing')

            def timeout_fast(instance, iterations, alpha, k, seed, limit):
                if iterations == 2:  # grasp_fast times out on its first attempt.
                    raise SolverTimeLimitExceeded(1., result(FULL, 1., timed_out=True, status='time_limit'))
                return solve_instance_grasp(instance, iterations, alpha, k, seed, limit)
            with patch('orienteering.pipeline.runner.solve_instance_grasp', side_effect=timeout_fast):
                _solve_scenarios(scenarios, records, 'testing', s, temp / 'res')
            saved = json.loads((temp / 'res' / 'a.json').read_text())
            self.assertTrue(saved['solver_outcomes']['grasp_fast']['timed_out'])
            s['_public']['solve']['existing_results'] = 'retry_timeouts'
            with patch('orienteering.pipeline.runner.solve_instance_grasp', wraps=solve_instance_grasp) as solver:
                _solve_scenarios(scenarios, records, 'testing', s, temp / 'res')
            self.assertEqual(solver.call_count, 1)
            saved = json.loads((temp / 'res' / 'a.json').read_text())
            self.assertFalse(saved['solver_outcomes']['grasp_fast']['timed_out'])
            with patch('orienteering.pipeline.runner.solve_instance_grasp',
                       side_effect=AssertionError('nothing left to retry')):
                _solve_scenarios(scenarios, records, 'testing', s, temp / 'res')


if __name__ == '__main__':
    unittest.main()
