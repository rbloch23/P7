"""Independent selection tests using tiny deterministic solver fixtures."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.instances.data import load_input
from orienteering.pipeline.runner import _solve_scenarios, run_experiment
from orienteering.pipeline.selection import load_evaluation_inputs, validate_saved


class EvaluationSelectionTests(unittest.TestCase):
    def setup_data(self, temp):
        s=load_settings(DEFAULT_SETTINGS_PATH)
        paths=[]
        for name,budget in [('a',200),('b',250)]:
            p=temp/(name+'.txt');p.write_text(f'{budget}\n0 0 0\n1 1 1\n2 0 0\n');paths.append(str(p))
        s['_public']['evaluation']['input']={'mode':'files','files':paths}
        s['_public']['solve']['grasp_variants']=[{'name':'fast','iterations':2,'alpha':.1,'k':1}]
        s['solver_selection']['solve']['testing']=['grasp']
        s['solver_selection']['evaluation']=['grasp']
        s['grasp']={'iterations':1,'alpha':.2,'seed':42,'k':1,'tau':50.0}
        s['solver_time_limit_seconds']=None
        s['paths']['results']=str(temp/'results')
        s['paths']['plots']=str(temp/'plots')
        s['paths']['scenario_manifest']=str(temp/'absent_manifest.json')
        records,scenarios=load_input(s,'evaluate','testing')
        _solve_scenarios(scenarios,records,'testing',s,temp/'results')
        return s,records,scenarios,paths

    def test_evaluate_independent_of_solve_selection_and_parameters(self):
        with TemporaryDirectory() as temp:
            temp=Path(temp);s,records,scenarios,paths=self.setup_data(temp)
            s['_public']['evaluation']['input']={'mode':'files','files':[paths[1]]}
            s['_public']['solve']['testing']['input']={'mode':'folder','directory':str(temp/'does_not_exist')}
            s['_public']['solve']['grasp_variants']=[]
            s['solver_selection']['solve']['testing']=['exact']
            s['grasp']['iterations']=999
            with patch('orienteering.pipeline.runner.load_settings',return_value=s), \
                 patch('orienteering.pipeline.runner.solve_instance_grasp',side_effect=AssertionError('No baseline solving')), \
                 patch('orienteering.pipeline.runner.solve_instance_exact',side_effect=AssertionError('No baseline solving')):
                run_experiment(stages=['evaluate'])
            comparison=json.loads((temp/'results'/'comparison.json').read_text())
            self.assertEqual([r['instance_id'] for r in comparison['instances']],['b'])
            self.assertEqual(set(comparison['instances'][0]['methods']),{'grasp','grasp_fast'})
            self.assertFalse((temp/'absent_manifest.json').exists())
            # Plotting uses evaluation input if plotting.input is absent, with no solve-config dependency.
            s['_public']['plotting']['input']={'mode':'files','files':[paths[1]]}
            from orienteering.plotting.commands import run_plot
            plots=run_plot(s,'plot_general_analytics',temp/'no_model.pt',temp/'results',temp/'plots')
            self.assertTrue(plots)
            selection=next((temp/'plots').rglob('score_boxplot.png.selection.json'))
            self.assertEqual(json.loads(selection.read_text())['instance_ids'],['b'])

    def test_grid_folder_and_files(self):
        with TemporaryDirectory() as temp:
            temp=Path(temp);s,records,scenarios,paths=self.setup_data(temp)
            for selection,expected in [({'mode':'folder','directory':str(temp)},['a','b']),
                                       ({'mode':'files','files':[paths[1]]},['b'])]:
                s['_public']['evaluation']['input']=selection
                actual,_,_=load_evaluation_inputs(s,temp/'results')
                self.assertEqual([r['instance_id'] for r in actual],expected)

    def test_changed_contents_and_missing_saved_result(self):
        with TemporaryDirectory() as temp:
            temp=Path(temp);s,records,scenarios,paths=self.setup_data(temp)
            Path(paths[0]).write_text('200\n0 0 0\n1 1 9\n2 0 0\n')
            with self.assertRaisesRegex(ValueError,'changed instance contents'):
                load_evaluation_inputs(s,temp/'results')
            new=temp/'new.txt';new.write_text('200\n0 0 0\n1 1 1\n2 0 0\n')
            s['_public']['evaluation']['input']={'mode':'files','files':[str(new)]}
            with self.assertRaises(ValueError):load_evaluation_inputs(s,temp/'results')

    def test_empty_and_duplicate_ids(self):
        with TemporaryDirectory() as temp:
            temp=Path(temp);s,_,_,paths=self.setup_data(temp)
            empty=temp/'empty';empty.mkdir()
            s['_public']['evaluation']['input']={'mode':'folder','directory':str(empty)}
            with self.assertRaisesRegex(ValueError,'No instances'):load_evaluation_inputs(s,temp/'results')
            other=temp/'other';other.mkdir();(other/'a.txt').write_text(Path(paths[0]).read_text())
            s['_public']['evaluation']['input']={'mode':'files','files':[paths[0],str(other/'a.txt')]}
            with self.assertRaisesRegex(ValueError,'unique stems'):load_evaluation_inputs(s,temp/'results')
