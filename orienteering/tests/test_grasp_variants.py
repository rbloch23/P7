"""Small isolated fixtures, not experiment data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.analysis.grasp_variants import variants_from_config, _metrics, _run_one, run_grasp_variants
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.core.runtime import SolverTimeLimitExceeded
from orienteering.instances.data import Instance


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance(vertices={1:(0.,0.),2:(1.,1.),3:(2.,0.)},
                                 scores={1:0.,2:1.,3:0.}, source=1,sink=3,budget=10.)
        self.parameters = {'alpha':.2,'iterations':2,'seed':42,'k':1}

    def test_grid(self):
        variants = variants_from_config({'alphas':[.1,.2,.1], 'iterations':[2,3]})
        self.assertEqual(len(variants),4)
        self.assertEqual(len({v['id'] for v in variants}),4)
        for config in ({'alphas':[-.1],'iterations':[2]}, {'alphas':[.1],'iterations':[0]},
                       {'alphas':[True],'iterations':[2]}, {'alphas':[.1],'iterations':[1.5]}):
            with self.assertRaises(ValueError): variants_from_config(config)

    def test_metrics(self):
        metrics = _metrics({'score':80,'runtime':2}, {'score':100,'runtime':10,'optimal':True})
        self.assertEqual(metrics['gap_percent'],20)
        self.assertEqual(metrics['runtime_improvement_percent'],80)
        self.assertTrue(metrics['reference_proven_optimal'])
        self.assertIsNone(_metrics({'score':1,'runtime':1},None)['gap_percent'])
        self.assertIsNone(_metrics({'score':1,'runtime':1},{'score':0,'runtime':0})['gap_percent'])

    def test_real_solver(self):
        result,outcome = _run_one(self.instance,self.parameters,None,'exclude')
        self.assertEqual(outcome['status'],'completed')
        self.assertEqual(result['score'],1)
        self.assertGreaterEqual(result['runtime'],0)

    def test_timeout_policies(self):
        incumbent = {'route':[1,3], 'score':0}
        for policy in ('exclude','keep_incumbent'):
            with patch('orienteering.analysis.grasp_variants.solve_instance_grasp',
                       side_effect=SolverTimeLimitExceeded(1,incumbent)):
                result,outcome=_run_one(self.instance,self.parameters,1,policy)
                self.assertTrue(outcome['timed_out'])
                self.assertEqual(result is None, policy=='exclude')

    def test_stage_real_solver_and_files(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        settings['_public']['evaluation']['grasp_variants']={'alphas':[.1,.5],'iterations':[1,2]}
        settings['solver_time_limit_seconds']=None
        with TemporaryDirectory() as temp:
            temp=Path(temp)
            source=temp/'unit.txt'; source.write_text('10\n0 0 0\n1 1 1\n2 0 0\n')
            records=[{'instance_id':'unit','path':str(source)}]
            with patch('orienteering.analysis.grasp_variants.load_input',return_value=(records,[('unit',self.instance)])):
                report=run_grasp_variants(settings,temp/'results',temp/'plots')
            comparison=json.loads((Path(report['results_directory'])/'comparison.json').read_text())
            self.assertEqual(len(comparison['instances'][0]['variants']),4)
            self.assertEqual(report['summary']['common_instance_count'],1)
            self.assertTrue(Path(report['plots'][0]).is_file())
            self.assertFalse((temp/'results'/'testing').exists())
            for entry in comparison['instances'][0]['variants'].values():
                self.assertEqual(entry['result']['score'],1)
                self.assertIsNone(entry['gap_percent'])


if __name__=='__main__': unittest.main()
