"""Isolated plotting fixtures, not experimental results."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from orienteering.plotting import charts


class BoxplotTests(unittest.TestCase):
    def render(self, comparison, metric):
        captured = {}
        def save(fig, path):
            captured['figure'] = fig
            return path
        def sidecar(path, data):
            captured['data'] = data
        with patch.object(charts, '_save', save), patch.object(charts, 'atomic_json', sidecar):
            charts._solution_boxplot(comparison, 'unit.png', metric)
        return captured

    def test_score_hides_exact_but_preserves_computations(self):
        comparison = {'instances': [{'methods': {
            'exact': {'objective_score': 100, 'runtime': 10},
            'grasp': {'objective_score': 80, 'runtime': 2},
            'gat_exact': {'objective_score': 90, 'runtime': 3},
        }}]}
        score = self.render(comparison, 'score')
        runtime = self.render(comparison, 'runtime')
        self.assertEqual(score['data']['methods'], runtime['data']['methods'])
        self.assertEqual(score['data']['methods']['grasp']['deviations'], [20])
        self.assertEqual(score['data']['methods']['gat_exact']['deviations'], [10])
        self.assertEqual(score['data']['methods']['exact']['deviations'], [0])
        self.assertEqual(score['data']['hidden_methods'], ['exact'])
        self.assertEqual(runtime['data']['hidden_methods'], [])
        self.assertNotIn('exact', [t.get_text() for t in score['figure'].axes[0].get_xticklabels()])
        self.assertIn('exact', [t.get_text() for t in runtime['figure'].axes[0].get_xticklabels()])
        self.assertIn('pexact', [t.get_text() for t in runtime['figure'].axes[0].get_xticklabels()])
        self.assertNotIn('gat_exact', [t.get_text() for t in runtime['figure'].axes[0].get_xticklabels()])
        self.assertIn('GRASP', [t.get_text() for t in runtime['figure'].axes[0].get_xticklabels()])
        self.assertEqual(runtime['figure'].axes[0].get_yscale(), 'log')
        self.assertIsNot(score['figure'], runtime['figure'])
        plt.close('all')

    def test_latex_tables_include_observations_and_statistics(self):
        comparison = {'instances': [
            {'instance_id': 'case_1 & special', 'methods': {
                'exact': {'objective_score': 100, 'runtime': 10},
                'gat_exact': {'objective_score': 80, 'runtime': 3},
                'grasp': {'objective_score': 90, 'runtime': 2},
                'grasp_fast': {'objective_score': 70, 'runtime': 1},
            }},
            {'instance_id': 'case2', 'methods': {
                'exact': {'objective_score': 200, 'runtime': 20},
                'gat_exact': {'objective_score': 200, 'runtime': 4},
                'grasp': {'objective_score': 100, 'runtime': 2},
                'grasp_fast': {'objective_score': 160, 'runtime': 2},
            }},
            {'instance_id': 'case3', 'methods': {
                'exact': {'objective_score': 0, 'runtime': 30},
                'gat_exact': {'objective_score': 1, 'runtime': 5},
                'grasp': {'objective_score': 0, 'runtime': 3},
                'grasp_fast': {'objective_score': 0, 'runtime': 4},
            }},
            {'instance_id': 'case4', 'methods': {
                'exact': {'objective_score': 100, 'runtime': 40},
                'gat_exact': {'objective_score': 100, 'runtime': 6},
                'grasp': {'objective_score': 120, 'runtime': 4},
                'grasp_fast': {'objective_score': 100, 'runtime': 5},
            }},
        ]}
        with TemporaryDirectory() as temp:
            path = charts.save_comparison_tables_latex(comparison, Path(temp) / 'tables.tex')
            text = path.read_text(encoding='utf-8')

        self.assertIn(r'\usepackage{longtable}', text)
        self.assertIn(r'Instance & exact & pexact & GRASP & GRASP\_fast \\', text)
        self.assertIn(r'case\_1 \& special & 10.000 & 3.000 & 2.000 & 1.000 \\', text)
        self.assertIn(r'Minimum & 10.000 & 3.000 & 2.000 & 1.000 \\', text)
        self.assertIn(r'Lower quartile & 17.500 & 3.750 & 2.000 & 1.750 \\', text)
        self.assertIn(r'Median & 25.000 & 4.500 & 2.500 & 3.000 \\', text)
        self.assertIn(r'Maximum & 40.000 & 6.000 & 4.000 & 5.000 \\', text)
        self.assertIn(r'Mean & 25.000 & 4.500 & 2.750 & 3.000 \\', text)
        self.assertIn(r'case\_1 \& special & 20.000 & 10.000 & 30.000 \\', text)
        self.assertIn(r'case3 & -- & 0.000 & 0.000 \\', text)
        self.assertIn(r'Upper quartile & 10.000 & 20.000 & 22.500 \\', text)
        self.assertEqual(text.count(r'\begin{longtable}'), 2)

    def test_gat_exact_runtime_adds_pruning_when_not_already_included(self):
        comparison = {'instances': [{'instance_id': 'case', 'methods': {
            'exact': {'objective_score': 100, 'runtime': 10},
            'gat_exact': {'objective_score': 90, 'runtime': 3, 'pruning_runtime': 2},
        }}]}
        result = self.render(comparison, 'runtime')
        self.assertEqual(result['data']['methods']['gat_exact']['runtimes'], [5.0])

    def test_latex_tables_render_timed_out_solvers_as_missing(self):
        comparison = {'instances': [{'instance_id': 'timeout case', 'methods': {
            'exact': {'objective_score': 100, 'runtime': 120, 'timed_out': True},
            'gat_exact': {'objective_score': 90, 'runtime': 180, 'status': 'time_limit'},
            'grasp': {'objective_score': 80, 'runtime': 2},
        }}]}
        with TemporaryDirectory() as temp:
            path = charts.save_comparison_tables_latex(comparison, Path(temp) / 'tables.tex')
            text = path.read_text(encoding='utf-8')
        self.assertIn(r'timeout case & -- & -- & 2.000 & -- \\', text)
        self.assertNotIn(r'timeout case & 120.000', text)

    def test_zero_and_missing_reference_unchanged(self):
        comparison = {'instances': [
            {'methods': {'exact': {'objective_score': 0, 'runtime': 1},
                         'grasp': {'objective_score': 0, 'runtime': .1}}},
            {'methods': {'grasp': {'objective_score': 1, 'runtime': .1}}},
        ]}
        score = self.render(comparison, 'score')
        self.assertEqual(score['data']['methods']['grasp']['deviations'], [0])
        self.assertEqual(score['data']['methods']['grasp']['undefined'], 0)
        plt.close('all')

    def test_exact_only_score_is_empty_not_exact_box(self):
        result = self.render({'instances': [{'methods': {
            'exact': {'objective_score': 1, 'runtime': 1}}}]}, 'score')
        self.assertEqual(result['data']['displayed_methods'], [])
        self.assertEqual(result['data']['hidden_methods'], ['exact'])
        plt.close('all')
