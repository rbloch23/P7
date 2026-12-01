"""Hard-cap tests use isolated deterministic instances, not experimental data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from orienteering.instances.data import Instance
from orienteering.model.pruning import prune_vertices
from orienteering.model.pruning_limit import pruning_limit, validate_upper_bound
from orienteering.pipeline.evaluation import evaluate_gat_exact
from orienteering.plotting.charts import (
    plot_node_importance_by_threshold,
    plot_average_node_importance_by_threshold,
    plot_pruning_scatter,
)


class PruningLimitTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance(vertices={n:(float(n),0.) for n in range(1,11)},
                                 scores={n:1. for n in range(1,11)},source=1,sink=10,budget=200.)
        self.probabilities = {n:n/20 for n in range(1,11)}

    def test_percentage_and_endpoint_protection(self):
        reduced,removed=prune_vertices(self.instance,self.probabilities,100,upper_bound={
            'enabled':True,'mode':'percentage','value':30})
        self.assertEqual(removed,{2,3,4})
        self.assertIn(1,reduced.vertices);self.assertIn(10,reduced.vertices)
        self.assertEqual(pruning_limit(10,200,100,{'enabled':True,'mode':'percentage','value':100})['maximum_removed_nodes'],8)

    def test_ratio_uses_tmax_ratio_not_absolute_budget(self):
        a=pruning_limit(100,200,100,{'enabled':True,'mode':'nodes_per_tmax','value':1})
        b=pruning_limit(100,250,100,{'enabled':True,'mode':'nodes_per_tmax','value':1})
        self.assertEqual(a['maximum_removed_nodes'],50)
        self.assertEqual(b['maximum_removed_nodes'],40)
        self.assertEqual(b['tmax_ratio'],2.5)

    def test_ratio_multiplier_and_map_scaling(self):
        options={'enabled':True,'mode':'nodes_per_tmax','value':.5}
        self.assertEqual(pruning_limit(50,200,100,options)['maximum_removed_nodes'],12)
        self.assertEqual(pruning_limit(50,400,200,options)['maximum_removed_nodes'],12)

    def test_zero_and_disabled(self):
        for mode in ('percentage','nodes_per_tmax'):
            _,removed=prune_vertices(self.instance,self.probabilities,100,
                upper_bound={'enabled':True,'mode':mode,'value':0})
            self.assertEqual(removed,set())
        _,removed=prune_vertices(self.instance,self.probabilities,100,upper_bound={'enabled':False})
        self.assertEqual(len(removed),8)

    def test_all_pruning_methods_are_capped(self):
        options={'enabled':True,'mode':'percentage','value':20}
        for method in ('percentage','threshold','elbow'):
            with patch('orienteering.model.pruning.select_elbow_threshold',return_value=1):
                _,removed=prune_vertices(self.instance,self.probabilities,100,method=method,
                    importance_threshold=1,upper_bound=options)
            self.assertEqual(removed,{2,3})

    def test_cap_never_forces_extra_removals(self):
        _,removed=prune_vertices(self.instance,self.probabilities,method='threshold',importance_threshold=.11,
            upper_bound={'enabled':True,'mode':'percentage','value':80})
        self.assertEqual(removed,{2})

    def test_ties_are_deterministic(self):
        probabilities={n:.5 for n in self.instance.vertices}
        _,removed=prune_vertices(self.instance,probabilities,100,
            upper_bound={'enabled':True,'mode':'percentage','value':20})
        self.assertEqual(removed,{2,3})

    def test_invalid_settings(self):
        for options in ({'enabled':1},{'mode':'unknown'},{'value':-1},{'value':101},
                        {'value':float('nan')},{'value':True},{'unknown':1}):
            with self.assertRaises(ValueError):validate_upper_bound(options)
        with self.assertRaises(ValueError):
            pruning_limit(50,0,100,{'enabled':True,'mode':'nodes_per_tmax','value':1})

    def test_evaluation_passes_cap_and_records_actual_removal(self):
        def exact(instance,*args):
            return {'route':[1,10],'score':2.,'runtime':.01,'optimal':True}
        with patch('orienteering.pipeline.evaluation.predict_relevance',return_value=self.probabilities), \
             patch('orienteering.pipeline.evaluation.solve_instance_exact',side_effect=exact):
            result=evaluate_gat_exact(self.instance,object(),100,100,upper_bound={
                'enabled':True,'mode':'percentage','value':30})
        self.assertEqual(result['pruned_node_count'],3)
        self.assertEqual(result['actual_pruned_percentage'],30)
        self.assertEqual(result['pruning_upper_bound']['maximum_removed_nodes'],3)
        self.assertTrue(result['runtime_includes_pruning'])
        self.assertGreaterEqual(result['inference_runtime'],0)
        self.assertGreaterEqual(result['pruning_runtime'],0)
        self.assertGreaterEqual(result['runtime'],result['pruning_runtime'])

    def test_plots_distinguish_cap_from_threshold_proposal(self):
        row={'instance_id':'unit','node_importance':self.probabilities,'source':1,'sink':10,
             'pruning_threshold':1.,'pruning_upper_bound':pruning_limit(10,200,100,{
                 'enabled':True,'mode':'percentage','value':30}),
             'actual_removed_nodes':[2,3,4],'actual_pruned_percentage':30.}
        captured=[]
        def save(fig,path,data=None):
            captured.append((
                fig.axes[0].get_legend_handles_labels()[1],
                data,
                fig.axes[1].get_legend(),
            ))
            plt.close(fig);return Path(path)
        with patch('orienteering.plotting.charts._save',save):
            plot_node_importance_by_threshold(row,[0,.5,1],'unit.png')
            plot_node_importance_by_threshold(row,[0,.5,1],'clean.png',show_peaks=False,show_pruning_threshold=False)
            plot_node_importance_by_threshold(row,[0,.5,1],'regular.png',show_max_pruning_limit=False)
            plot_average_node_importance_by_threshold([row],[0,.5,1],'average.png')
        self.assertIn('Maximum nodes pruned',captured[0][0])
        self.assertEqual(captured[0][1]['actual_pruned_node_count'],3)
        self.assertNotIn('Maximum nodes pruned',captured[1][0])
        self.assertIsNone(captured[1][2])
        self.assertNotIn('Maximum nodes pruned',captured[2][0])
        self.assertIn('Mean pruning upper bound',captured[3][0])

    def test_nodes_per_tmax_plot_marks_cap_threshold(self):
        row = {
            'instance_id': 'unit',
            'node_importance': self.probabilities,
            'source': 1,
            'sink': 10,
            'pruning_upper_bound': pruning_limit(
                10, 200, 100, {'enabled': True, 'mode': 'nodes_per_tmax', 'value': 1},
            ),
        }
        captured = {}
        def save(figure, path, data=None):
            cap_line = next(line for line in figure.axes[0].lines if line.get_label() == 'Maximum pruning threshold')
            max_nodes_line = next(line for line in figure.axes[0].lines if line.get_label() == 'Maximum nodes pruned')
            line = next(
                line for line in figure.axes[0].lines
                if line.get_label() == 'Maximum pruning threshold'
            )
            captured['x'] = list(line.get_xdata())
            captured['threshold'] = data['maximum_nodes_per_tmax_pruning_threshold']
            captured['color'] = (cap_line.get_color(), max_nodes_line.get_color())
            plt.close(figure)
            return Path(path)
        with patch('orienteering.plotting.charts._save', save):
            plot_node_importance_by_threshold(
                row, [0, .5, 1], 'cap.png', show_nodes_per_tmax=True,
            )
        self.assertEqual(captured['x'], [captured['threshold'], captured['threshold']])
        self.assertEqual(captured['color'][0], captured['color'][1])

    def test_pruning_scatter_counts_pruned_nodes_outside_exact_route(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'pruning_scatter.png'
            plot_pruning_scatter([{
                'instance_id': 'unit',
                'removed_nodes': [2, 3, 7],
                'exact_route': [1, 2, 4, 8],
            }], path)
            data = json.loads(Path(str(path) + '.curve.json').read_text())
        self.assertEqual(data['observations'], [{
            'instance_id': 'unit',
            'optimal_pruned_nodes': 1,
            'non_optimal_pruned_nodes': 2,
        }])

    def test_pruning_scatter_labels_overlapping_observations_in_the_dot(self):
        captured = {}

        def save(figure, path, data=None):
            axes = figure.axes[0]
            figure.canvas.draw()
            captured['x_ticks'] = axes.get_xticks()
            captured['y_ticks'] = axes.get_yticks()
            captured['coordinates'] = axes.collections[0].get_offsets()
            captured['annotations'] = [item.get_text() for item in axes.texts]
            captured['annotation_fontsize'] = axes.texts[0].get_fontsize()
            captured['dots'] = data['dots']
            plt.close(figure)
            return Path(path)

        rows = [{
            'instance_id': iid,
            'removed_nodes': [2],
            'exact_route': [1, 2, 4],
        } for iid in ('first', 'second')]
        with patch('orienteering.plotting.charts._save', save):
            plot_pruning_scatter(rows, 'overlap.png')
        self.assertTrue(all(float(value).is_integer() for value in captured['x_ticks']))
        self.assertTrue(all(float(value).is_integer() for value in captured['y_ticks']))
        self.assertEqual(len(captured['coordinates']), 1)
        self.assertEqual(tuple(captured['coordinates'][0]), (1, 0))
        self.assertEqual(captured['annotations'], ['2'])
        self.assertEqual(captured['annotation_fontsize'], plt.rcParams['font.size'] - 2)
        self.assertEqual(captured['dots'][0]['observation_count'], 2)
        self.assertEqual(captured['dots'][0]['instance_ids'], ['first', 'second'])

    def test_single_settings_file_and_removed_import_stage(self):
        from orienteering.core.config import DEFAULT_SETTINGS_PATH, STAGE_ORDER, load_settings
        self.assertEqual([p.name for p in Path(DEFAULT_SETTINGS_PATH).parent.glob('*.json')],['settings.json'])
        self.assertNotIn('import_artifacts',STAGE_ORDER)
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        self.assertFalse(settings['pruning']['upper_bound']['enabled'])
