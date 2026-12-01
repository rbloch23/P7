"""Path-only stage selection and scenarios-only numeric CLI overrides."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
from orienteering.instances.data import load_input

ROOT = Path(__file__).resolve().parents[1]


class PathOnlyCliTests(unittest.TestCase):
    def invoke(self,*arguments):
        return subprocess.run([sys.executable,str(ROOT/'run.py'),*arguments],cwd=ROOT,
                              capture_output=True,text=True,timeout=30)

    def test_numeric_flags_rejected_for_every_non_generation_stage(self):
        for stage in ('solve','train','evaluate','plot','grasp_analysis','all'):
            result=self.invoke('--stage',stage,'--n','50','--tmax','2')
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertIn('scenarios',result.stderr)

    def test_old_eval_and_model_numeric_flags_are_removed(self):
        for flag in ('--eval-n','--eval-tmax','--model-n','--model-tmax','--model-training-count'):
            result=self.invoke('--stage','evaluate',flag,'50')
            self.assertEqual(result.returncode,2)
            self.assertIn('unrecognized arguments',result.stderr)

    def test_scenarios_overrides_generate_only_requested_dimensions(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            config=json.loads(Path(DEFAULT_SETTINGS_PATH).read_text())
            config['output_directory']=str(root/'output')
            config['generation'].update(training_count=1,testing_count=1,
                training_directory=str(root/'train'),testing_directory=str(root/'test'),
                node_counts=[50],tmax_ratios=[2.0])
            settings=root/'settings.json';settings.write_text(json.dumps(config))
            result=self.invoke('--settings',str(settings),'--stage','scenarios','--n','4','--tmax','3')
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            files=list((root/'train').rglob('*.txt'))+list((root/'test').rglob('*.txt'))
            self.assertEqual(len(files),2)
            self.assertTrue(all('_n4_tmax_3.0_' in file.name for file in files))
            self.assertEqual(json.loads(settings.read_text())['generation']['node_counts'],[50])

    def test_path_overrides_are_passed_to_runner(self):
        spec=importlib.util.spec_from_file_location('path_only_entry',ROOT/'run.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.object(sys,'argv',['run.py','--stage','evaluate','--eval-folder','instances/subset']), \
             patch('orienteering.pipeline.runner.run_experiment',return_value={}) as runner:
            self.assertEqual(module.main(),0)
        self.assertEqual(runner.call_args.kwargs['evaluation_input'],{'mode':'folder','directory':'instances/subset'})

    def test_pruning_scatter_is_a_cli_stage(self):
        spec=importlib.util.spec_from_file_location('pruning_scatter_entry',ROOT/'run.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.object(sys,'argv',['run.py','--stage','pruning_scatter']), \
             patch('orienteering.pipeline.runner.run_experiment',return_value={}) as runner:
            self.assertEqual(module.main(),0)
        self.assertEqual(runner.call_args.kwargs['stages'],['pruning_scatter'])

    def test_grid_or_numeric_settings_selection_is_rejected(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        for selection in ({'mode':'grid','n':[50],'tmax':[2.]},
                          {'mode':'folder','directory':'instances/testing','n':[50]}):
            settings['_public']['train']['input']=selection
            with self.assertRaisesRegex(ValueError,'path'):
                load_input(settings,'train','training')

    def test_invalid_generation_values_and_mixed_stages_rejected(self):
        for arguments in (['--n','1'],['--tmax','nan'],['--tmax','0']):
            self.assertEqual(self.invoke('--stage','scenarios',*arguments).returncode,2)
        result=self.invoke('--stage','scenarios','--stage','solve','--n','50')
        self.assertEqual(result.returncode,2)
