"""Plain-file workflow regression tests; tiny fixtures are not experiment data."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.instances.data import load_input
from orienteering.pipeline.runner import _solve_scenarios
from orienteering.pipeline.files import read_selected,validate_row,find_result
from orienteering.model.graphs import _run_dataset_stage
from orienteering.pipeline.evaluation import _persist_evaluation
from orienteering.plotting.commands import run_plot


class FolderWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.inputs=self.root/'inputs';self.inputs.mkdir()
        for name,reward in [('a',1),('b',2)]:
            (self.inputs/(name+'.txt')).write_text(f'200\n0 0 0\n1 1 {reward}\n2 0 0\n')
        self.results=self.root/'shared_solutions'
        self.s=load_settings(DEFAULT_SETTINGS_PATH)
        self.s['grasp']={'iterations':2,'alpha':.2,'seed':1,'k':1,'tau':50.}
        self.s['_public']['solve']['grasp_variants']=[]
        self.s['solver_selection']['solve']={'training':['grasp'],'testing':['grasp']}
        self.s['solver_selection']['evaluation']=['grasp']
        self.s['solver_time_limit_seconds']=None
        self.s['paths']['scenario_manifest']=str(self.root/'absent_manifest.json')
        self.s['paths']['results']=str(self.root/'reports')
        for split in ('training','testing'):
            self.s['_public']['solve'][split].update(input={'mode':'folder','directory':str(self.inputs)},results_directory=str(self.results))
        for stage in ('train','evaluation','plotting'):
            self.s['_public'][stage].update(input={'mode':'folder','directory':str(self.inputs)},results_directory=str(self.results))
        self.s['_public']['train'].update(label_k=1,label_tau=50.,grasp_method='grasp')
        self.s['_public']['evaluation']['output_directory']=str(self.root/'evaluation_run')
        self.records,self.scenarios=load_input(self.s,'train','training')

    def solve(self):
        return _solve_scenarios(self.scenarios,self.records,'training',self.s,self.root/'reports')

    def test_seed_and_solver_changes_do_not_recompute_or_block_training(self):
        self.solve()
        self.s['grasp'].update(seed=999,iterations=999,alpha=.9,k=99,tau=1)
        self.s['_public']['solve']['training']['input']={'mode':'folder','directory':'not_selected'}
        with patch('orienteering.pipeline.runner.solve_instance_grasp',side_effect=AssertionError('No recompute')):
            self.solve()
        self.s['solver_selection']['solve']['training']=['exact']
        examples=_run_dataset_stage(self.s,{},self.root/'unused',self.root/'dataset.json')
        self.assertEqual(len(examples),2)
        self.assertFalse((self.root/'absent_manifest.json').exists())
        self.assertEqual(json.loads((self.results/'a.json').read_text())['solver_parameters']['grasp']['grasp']['seed'],1)

    def test_selection_reorder_and_moved_folder_are_allowed(self):
        self.solve()
        subset=self.root/'subset';subset.mkdir()
        (subset/'b.txt').write_bytes((self.inputs/'b.txt').read_bytes())
        self.s['_public']['train']['input']={'mode':'folder','directory':str(subset)}
        records,scenarios,rows=read_selected(self.s,'train','training')
        self.assertEqual([r['instance_id'] for r in rows],['b'])
        self.s['grasp']['seed']=100
        with patch('orienteering.pipeline.runner.solve_instance_grasp',side_effect=AssertionError('No recompute')):
            _solve_scenarios(scenarios,records,'training',self.s,self.root/'reports')

    def test_error_policy_preserves_file(self):
        self.solve();before=(self.results/'a.json').read_bytes()
        self.s['_public']['solve']['existing_results']='error'
        with self.assertRaises(FileExistsError):self.solve()
        self.assertEqual(before,(self.results/'a.json').read_bytes())

    def test_overwrite_policy_actually_recomputes(self):
        self.solve();self.s['_public']['solve']['existing_results']='overwrite'
        self.s['grasp']['seed']=77
        from orienteering.solvers.grasp import solve_instance_grasp
        with patch('orienteering.pipeline.runner.solve_instance_grasp',wraps=solve_instance_grasp) as solver:
            self.solve()
        self.assertEqual(solver.call_count,2)
        row=json.loads((self.results/'a.json').read_text())
        self.assertEqual(row['solver_parameters']['grasp']['grasp']['seed'],77)

    def test_changed_content_and_invalid_score_are_rejected(self):
        rows=self.solve()
        changed=deepcopy(self.scenarios[0][1]);changed.scores[2]=9
        with self.assertRaisesRegex(ValueError,'changed instance'):validate_row(rows[0],changed)
        rows[0]['grasp']['score']=999
        with self.assertRaises(ValueError):validate_row(rows[0],self.scenarios[0][1])

    def test_missing_and_ambiguous_results_fail_clearly(self):
        with self.assertRaisesRegex(ValueError,'Missing saved result'):read_selected(self.s,'train','training')
        self.solve();duplicate=self.results/'duplicate';duplicate.mkdir()
        (duplicate/'a.json').write_bytes((self.results/'a.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'Ambiguous'):find_result(self.results,'a')

    def test_evaluation_output_and_historical_plot_are_independent(self):
        self.solve()
        before=(self.results/'a.json').read_bytes()
        records,scenarios,rows=read_selected(self.s,'evaluation','testing')
        _persist_evaluation(scenarios,rows,self.s,self.root/'no_model.pt',self.root/'reports',records=records)
        self.assertEqual(before,(self.results/'a.json').read_bytes())
        self.assertTrue((self.root/'evaluation_run'/'a.json').is_file())
        self.s['_public']['plotting']['results_directory']=str(self.root/'evaluation_run')
        self.s['pruning']={'method':'threshold','importance_threshold':.99}
        self.s['grasp']['seed']=999
        plots=run_plot(self.s,'plot_general_analytics',self.root/'deleted_model.pt',self.root/'unused',self.root/'plots')
        tables = next(path for path in plots if path.name == 'comparison_tables.tex')
        self.assertIn(r'\begin{longtable}', tables.read_text(encoding='utf-8'))

    def test_pruning_scatter_uses_only_completed_exact_instances(self):
        from orienteering.instances.data import validate_route
        from orienteering.pipeline.files import signature

        results = self.root / 'pruning_results'
        results.mkdir()
        for iid, instance in self.scenarios:
            route = [instance.source, instance.sink]
            score = validate_route(instance, route, 0).score
            row = {
                'instance_id': iid,
                'content_signature': signature(instance),
                'instance_file': str(self.inputs / f'{iid}.txt'),
                'exact': {'route': route, 'score': score, 'optimal': True},
                'gat_exact': {'route': route, 'score': score, 'removed_nodes': [2]},
            }
            if iid == 'a':
                row['evaluation_outcomes'] = {
                    'grasp': {'status': 'time_limit', 'timed_out': True},
                }
            (results / f'{iid}.json').write_text(json.dumps(row))
        self.s['_public']['plotting']['results_directory'] = str(results)
        plots = run_plot(self.s, 'pruning_scatter', None, self.root / 'unused', self.root / 'plots')
        image = next(path for path in plots if path.suffix == '.png')
        selection = json.loads(Path(str(image) + '.selection.json').read_text())
        data = json.loads(Path(str(image) + '.curve.json').read_text())
        table = next(path for path in plots if path.name == 'pruning_scatter_table.tex')
        self.assertEqual(selection['instance_ids'], ['b'])
        self.assertEqual([row['instance_id'] for row in data['observations']], ['b'])
        self.assertEqual(data['observations'][0]['optimal_pruned_nodes'], 0)
        self.assertEqual(data['observations'][0]['non_optimal_pruned_nodes'], 1)
        tex = table.read_text()
        self.assertIn(r'\begin{longtable}{lrrr}', tex)
        self.assertIn(r'Instance & Non-opt & Opt & Total \\', tex)
        self.assertIn(r'N=3, tmax=200, ID=b & 1 & 0 & 1 \\', tex)
        self.assertIn(r'Minimum & 1.000 & 0.000 & 1.000 \\', tex)
        self.assertIn(r'Lower quartile & 1.000 & 0.000 & 1.000 \\', tex)
        self.assertIn(r'Median & 1.000 & 0.000 & 1.000 \\', tex)
        self.assertIn(r'Upper quartile & 1.000 & 0.000 & 1.000 \\', tex)
        self.assertIn(r'Maximum & 1.000 & 0.000 & 1.000 \\', tex)
        self.assertIn(r'Mean & 1.000 & 0.000 & 1.000 \\', tex)

        for iid, _ in self.scenarios:
            row_path = results / f'{iid}.json'
            row = json.loads(row_path.read_text())
            row['evaluation_outcomes'] = {
                'grasp': {'status': 'time_limit', 'timed_out': True},
            }
            row_path.write_text(json.dumps(row))
        from orienteering.pipeline.runner import run_experiment
        config = deepcopy(self.s['_public'])
        config['output_directory'] = str(self.root / 'plots_without_completed')
        settings_path = self.root / 'pruning_scatter_settings.json'
        settings_path.write_text(json.dumps(config))
        self.assertEqual(run_experiment(settings_path, stages=['pruning_scatter'])['stages'], ['pruning_scatter'])
        self.assertFalse(list((self.root / 'plots_without_completed' / 'plots').rglob('pruning_scatter.png')))

        for iid, _ in self.scenarios:
            row_path = results / f'{iid}.json'
            row = json.loads(row_path.read_text())
            row.pop('evaluation_outcomes')
            row['exact']['optimal'] = False
            row_path.write_text(json.dumps(row))
        config['output_directory'] = str(self.root / 'plots_without_proven_exact')
        settings_path.write_text(json.dumps(config))
        run_experiment(settings_path, stages=['pruning_scatter'])
        self.assertFalse(list((self.root / 'plots_without_proven_exact' / 'plots').rglob('pruning_scatter.png')))

    def test_missing_required_label_method_is_not_silently_replaced(self):
        self.solve();self.s['_public']['train']['grasp_method']='grasp_unknown'
        with self.assertRaisesRegex(ValueError,'labels unavailable'):
            _run_dataset_stage(self.s,{},self.root/'unused',self.root/'dataset.json')

    def test_training_stage_has_no_manifest_dependency(self):
        self.solve()
        from orienteering.model.training import _run_training_stage
        with patch('orienteering.model.training.train_gat',return_value={'trained':True}) as trainer:
            result=_run_training_stage(self.s,self.root/'dataset.json',self.root/'model.pt',self.root/'model.json')
        self.assertTrue(result['trained'])
        self.assertEqual(len(trainer.call_args.args[0]),2)
        self.assertFalse((self.root/'absent_manifest.json').exists())

    def test_cli_solve_reuses_after_seed_change_and_evaluates_without_manifest(self):
        import subprocess,sys,os
        project=Path(__file__).resolve().parents[1]
        config=json.loads(Path(DEFAULT_SETTINGS_PATH).read_text())
        config['output_directory']=str(self.root/'cli_output')
        config['solve']['grasp_variants']=[]
        training_inputs=self.root/'cli_training';training_inputs.mkdir()
        (training_inputs/'train.txt').write_text('200\n0 0 0\n1 1 3\n2 0 0\n')
        config['solve']['grasp'].update(iterations=2,k=1)
        for split in ('training','testing'):
            config['solve'][split].update(input={'mode':'folder','directory':str(training_inputs if split=='training' else self.inputs)},
                results_directory=str(self.results/split),solvers=['grasp'])
        config['evaluation'].update(input={'mode':'folder','directory':str(self.inputs)},
            results_directory=str(self.results/'testing'),output_directory=str(self.root/'cli_evaluation'),methods=['grasp'])
        config['plotting'].update(input={'mode':'folder','directory':str(self.inputs)},
            results_directory=str(self.root/'cli_evaluation'),split='testing')
        path=self.root/'settings.json'
        def run(stage):
            path.write_text(json.dumps(config))
            result=subprocess.run([sys.executable,str(project/'run.py'),'--settings',str(path),'--stage',stage],
                cwd=project,env={**os.environ,'MPLBACKEND':'Agg'},capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            return result.stdout
        run('solve')
        before=(self.results/'testing'/'a.json').read_bytes()
        config['solve']['grasp']['seed']=999
        self.assertIn('reused saved result',run('solve'))
        self.assertEqual(before,(self.results/'testing'/'a.json').read_bytes())
        (self.root/'cli_output'/'scenarios.json').unlink(missing_ok=True)
        run('evaluate')
        run('plot_instances')
        self.assertTrue(list((self.root/'cli_output'/'plots').rglob('grasp.png')))
