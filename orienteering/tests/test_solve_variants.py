"""Tiny deterministic fixtures, not experimental performance results."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.core.artifacts import validate_solutions, solve_parameters, dataset_signature
from orienteering.instances.data import Instance
from orienteering.pipeline.runner import _solve_scenarios
from orienteering.pipeline.evaluation import _persist_evaluation
from orienteering.solvers.methods import grasp_methods, expand_methods


class SolveVariantTests(unittest.TestCase):
    def settings(self):
        s=load_settings(DEFAULT_SETTINGS_PATH)
        s['_public']['solve']['grasp_variants']=[{'name':'fast','alpha':.1,'iterations':2,'k':1},
                                                {'name':'deep','alpha':.5,'iterations':3,'k':1}]
        s['grasp']={'iterations':1,'alpha':.2,'k':1,'seed':42,'tau':50.0}
        s['solver_selection']['solve']={'training':['grasp'],'testing':['grasp']}
        s['solver_selection']['evaluation']=['grasp']
        s['solver_time_limit_seconds']=None
        return s

    def test_expansion_validation_and_split(self):
        s=self.settings()
        self.assertEqual(expand_methods(['grasp'],s,'testing'),['grasp','grasp_fast','grasp_deep'])
        self.assertEqual(expand_methods(['grasp_fast'],s,'testing'),['grasp_fast'])
        s['_public']['solve']['grasp_variants']={'testing':[{'name':'fast','iterations':2}]}
        self.assertEqual(list(grasp_methods(s,'training')),['grasp'])
        with self.assertRaises(ValueError):expand_methods(['grasp_unknown'],s,'testing')
        s['_public']['solve']['grasp_variants']=[{'name':'x','alpha':2}]
        with self.assertRaises(ValueError):grasp_methods(s,'testing')

    def test_solve_cache_evaluate_plot_and_label_selection(self):
        from orienteering.plotting.commands import run_plot
        from orienteering.model.graphs import _run_dataset_stage
        s=self.settings()
        instance=Instance(vertices={1:(0.,0.),2:(1.,1.),3:(2.,0.)},scores={1:0.,2:1.,3:0.},source=1,sink=3,budget=200.)
        with TemporaryDirectory() as temp:
            temp=Path(temp)
            source=temp/'unit.txt';source.write_text('200\n0 0 0\n1 1 1\n2 0 0\n')
            records=[{'instance_id':'unit','path':str(source)}]
            scenarios=[('unit',instance)]
            s['paths']['scenario_manifest']=str(temp/'manifest.json')
            s['paths']['results']=str(temp/'results')
            manifest={'training':records,'testing':records}
            (temp/'manifest.json').write_text(json.dumps(manifest))
            from orienteering.solvers.grasp import solve_instance_grasp
            with patch('orienteering.pipeline.runner.solve_instance_grasp', wraps=solve_instance_grasp) as solver:
                rows=_solve_scenarios(scenarios,records,'testing',s,temp/'results')
            self.assertEqual([(c.args[1],c.args[2]) for c in solver.call_args_list],[(1,.2),(2,.1),(3,.5)])
            for method in ('grasp','grasp_fast','grasp_deep'):
                self.assertEqual(rows[0][method]['score'],1)
                self.assertIn(method,rows[0]['solver_parameters'])
            validate_solutions(rows,scenarios,records,s,'testing')
            with patch('orienteering.pipeline.runner.solve_instance_grasp',side_effect=AssertionError('Must reuse cache')):
                cached=_solve_scenarios(scenarios,records,'testing',s,temp/'results')
            self.assertEqual(rows[0]['grasp_fast'],cached[0]['grasp_fast'])
            with patch('orienteering.solvers.grasp.solve_instance_grasp',side_effect=AssertionError('No solve during evaluation')):
                _persist_evaluation(scenarios,cached,s,temp/'absent.pt',temp/'results')
            comparison=json.loads((temp/'results'/'comparison.json').read_text())
            self.assertEqual(set(comparison['instances'][0]['methods']),{'grasp','grasp_fast','grasp_deep'})
            with patch('orienteering.plotting.commands.load_input',return_value=(records,scenarios)):
                plots=run_plot(s,'plot_general_analytics',temp/'absent.pt',temp/'results',temp/'plots')
                routes=run_plot(s,'plot_instances',temp/'absent.pt',temp/'results',temp/'plots')
            self.assertTrue(any('grasp_fast.png' in str(p) for p in routes))
            self.assertTrue(any('grasp_deep.png' in str(p) for p in routes))
            sidecar=next((temp/'plots').rglob('score_boxplot.png.comparison.json'))
            self.assertIn('grasp_fast',json.loads(sidecar.read_text())['methods'])
            # Actual training dataset generation and provenance with a selected variant.
            _solve_scenarios(scenarios,records,'training',s,temp/'results')
            s['_public']['train']['grasp_method']='grasp_deep'
            with patch('orienteering.model.graphs.load_input',return_value=(records,scenarios)):
                examples=_run_dataset_stage(s,manifest,temp/'results',temp/'dataset.json')
            data=json.loads((temp/'dataset.json').read_text())
            self.assertEqual(data[0]['labels'],[1,1,1])
            self.assertEqual(data[0]['tau'],50.0)
            s['_public']['solve']['grasp_variants'][0]['alpha']=.7
            with self.assertRaises(ValueError):validate_solutions(cached,scenarios,records,s,'testing')

    def test_scatter_includes_variants(self):
        from orienteering.plotting.charts import plot_gap_runtime_scatter
        with TemporaryDirectory() as temp:
            path=Path(temp)/'scatter.png'
            plot_gap_runtime_scatter({'instances':[{'instance_id':'unit','methods':{
                'exact':{'objective_score':100,'runtime':10},
                'grasp_fast':{'objective_score':80,'runtime':2},
                'grasp_deep':{'objective_score':90,'runtime':4}}}]},path)
            rows=json.loads(Path(str(path)+'.comparison.json').read_text())['observations']
            self.assertEqual({r['method'] for r in rows},{'grasp_fast','grasp_deep'})
            self.assertEqual(rows[0]['gap_percent'],10)


if __name__=='__main__':unittest.main()
