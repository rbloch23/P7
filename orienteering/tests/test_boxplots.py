"""Isolated plotting fixtures, not experimental results."""
import unittest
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
        self.assertEqual(score['data']['methods']['grasp']['deviations'], [-20])
        self.assertEqual(score['data']['methods']['gat_exact']['deviations'], [-10])
        self.assertEqual(score['data']['methods']['exact']['deviations'], [0])
        self.assertEqual(score['data']['hidden_methods'], ['exact'])
        self.assertEqual(runtime['data']['hidden_methods'], [])
        self.assertNotIn('exact', [t.get_text() for t in score['figure'].axes[0].get_xticklabels()])
        self.assertIn('exact', [t.get_text() for t in runtime['figure'].axes[0].get_xticklabels()])
        self.assertIsNot(score['figure'], runtime['figure'])
        plt.close('all')

    def test_zero_and_missing_reference_unchanged(self):
        comparison = {'instances': [
            {'methods': {'exact': {'objective_score': 0, 'runtime': 1},
                         'grasp': {'objective_score': 0, 'runtime': .1}}},
            {'methods': {'grasp': {'objective_score': 1, 'runtime': .1}}},
        ]}
        score = self.render(comparison, 'score')
        self.assertEqual(score['data']['methods']['grasp']['deviations'], [0])
        self.assertEqual(score['data']['methods']['grasp']['undefined'], 1)
        plt.close('all')

    def test_exact_only_score_is_empty_not_exact_box(self):
        result = self.render({'instances': [{'methods': {
            'exact': {'objective_score': 1, 'runtime': 1}}}]}, 'score')
        self.assertEqual(result['data']['displayed_methods'], [])
        self.assertEqual(result['data']['hidden_methods'], ['exact'])
        plt.close('all')
