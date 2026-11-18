from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH, configured_path
from orienteering.model.checkpoints import evaluation_checkpoint

class ModelPathTests(unittest.TestCase):
    def test_absolute_path_overrides_other_selectors(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        with TemporaryDirectory() as temp:
            path=Path(temp)/'chosen.pt';path.touch()
            settings['_public']['evaluation']['model_path']=str(path)
            settings['_public']['train']['checkpoint']={'n':[999],'tmax':[9],'training_count':999}
            self.assertEqual(evaluation_checkpoint(settings),path)

    def test_relative_path_uses_project_root(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        settings['_public']['evaluation']['model_path']='output/models/chosen.pt'
        with patch.object(Path,'is_file',return_value=True):
            self.assertEqual(evaluation_checkpoint(settings),configured_path('output/models/chosen.pt'))

    def test_missing_or_empty_explicit_path_does_not_fallback(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        for value in ('',123):
            settings['_public']['evaluation']['model_path']=value
            with self.assertRaises(ValueError):evaluation_checkpoint(settings)
        settings['_public']['evaluation']['model_path']='nonexistent/chosen.pt'
        with self.assertRaises(FileNotFoundError):evaluation_checkpoint(settings)

    def test_null_requires_explicit_model_path(self):
        settings=load_settings(DEFAULT_SETTINGS_PATH)
        settings['_public']['evaluation']['model_path']=None
        with self.assertRaisesRegex(ValueError,'evaluation.model_path'):
            evaluation_checkpoint(settings)
