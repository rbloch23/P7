"""Multiple-folder selections with isolated tiny instances."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import DEFAULT_SETTINGS_PATH, load_settings
from orienteering.instances.data import load_input

ROOT=Path(__file__).resolve().parents[1]

class FoldersInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.a=self.root/'group a';self.b=self.root/'group_b'
        self.a.mkdir();self.b.mkdir()
        (self.a/'a.txt').write_text('200\n0 0 0\n1 1 1\n2 0 0\n')
        nested=self.b/'nested';nested.mkdir()
        (nested/'b.txt').write_text('200\n0 0 0\n1 1 2\n2 0 0\n')
        self.settings=load_settings(DEFAULT_SETTINGS_PATH)
        self.selection={'mode':'folders','directories':[str(self.a),str(self.b)]}

    def test_all_stages_support_multiple_folders(self):
        for stage,section in [('train','train'),('evaluate','evaluation'),('plot','plotting'),('analysis','analysis')]:
            self.settings['_public'][section]['input']=self.selection
            records,_=load_input(self.settings,stage,'testing')
            self.assertEqual([r['instance_id'] for r in records],['a','b'])
        for split in ('training','testing'):
            self.settings['_public']['solve'][split]['input']=self.selection
            self.assertEqual(len(load_input(self.settings,'solve',split)[0]),2)

    def test_overlapping_and_repeated_folders_deduplicate(self):
        self.settings['_public']['train']['input']={'mode':'folders','directories':[
            str(self.root),str(self.a),str(self.b),str(self.a)]}
        records,_=load_input(self.settings,'train')
        self.assertEqual(len(records),2)

    def test_duplicate_stems_report_both_files(self):
        (self.b/'a.txt').write_bytes((self.a/'a.txt').read_bytes())
        self.settings['_public']['train']['input']=self.selection
        with self.assertRaisesRegex(ValueError,'unique stems') as caught:
            load_input(self.settings,'train')
        self.assertIn(str(self.a),str(caught.exception))
        self.assertIn(str(self.b),str(caught.exception))

    def test_invalid_lists_and_missing_folders(self):
        for directories in ([],None,'not-a-list',[None],[''],[str(self.root/'missing')]):
            self.settings['_public']['train']['input']={'mode':'folders','directories':directories}
            with self.assertRaises(ValueError):load_input(self.settings,'train')

    def test_cli_plural_path_overrides(self):
        spec=importlib.util.spec_from_file_location('folders_entry',ROOT/'run.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for stage,flag,key in [('evaluate','--eval-folders','evaluation_input'),('plot','--plot-folders','plot_input')]:
            with patch.object(sys,'argv',['run.py','--stage',stage,flag,str(self.a),str(self.b)]), \
                 patch('orienteering.pipeline.runner.run_experiment',return_value={}) as runner:
                self.assertEqual(module.main(),0)
            self.assertEqual(runner.call_args.kwargs[key],self.selection)

    def test_runner_accepts_plural_plot_selection(self):
        from orienteering.pipeline.runner import run_experiment
        with patch('orienteering.plotting.commands.run_plot') as renderer:
            run_experiment(stages=['plot_instances'],plot_input=self.selection)
        self.assertEqual(renderer.call_args.args[0]['_public']['plotting']['input'],self.selection)
