"""Run with: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.model.checkpoints import (
    canonical_selection, checkpoint_path, resolve_checkpoint, selection_from_examples,
)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.selection = {'n': [50], 'tmax': [2.0], 'training_count': 250}

    def test_canonical_name(self):
        self.assertEqual(checkpoint_path('models', self.selection).name,
                         'gat_n_50_tmax_2_train_250.pt')
        selection = {'n': [100, 50, 50], 'tmax': [2.5, 2.0, 2], 'training_count': 500}
        self.assertEqual(checkpoint_path('models', selection).name,
                         'gat_n_50-100_tmax_2-2.5_train_500.pt')

    def test_actual_eligible_count(self):
        # Structural fixtures only; these are not experiment results.
        examples = [{'instance_id': str(i), 'node_ids': [1, 2, 3],
                     'features': [[0] * 8 + [2.5]]} for i in range(3)]
        self.assertEqual(selection_from_examples(examples),
                         {'n': [3], 'tmax': ['2.5'], 'training_count': 3})

    def test_selection_and_fallback(self):
        with TemporaryDirectory() as temp:
            legacy = Path(temp) / 'gat_model.pt'
            self.assertEqual(resolve_checkpoint(legacy), legacy)
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint(legacy, self.selection)
            named = checkpoint_path(temp, self.selection)
            named.touch()
            self.assertEqual(resolve_checkpoint(legacy, self.selection), named)
            (Path(temp) / 'active_model.json').write_text(json.dumps({'selection': self.selection}))
            self.assertEqual(resolve_checkpoint(legacy), named)

    def test_invalid_parameters(self):
        for selection in ({'n': [50]}, {**self.selection, 'training_count': 0},
                          {**self.selection, 'n': [1.5]}, {**self.selection, 'tmax': [float('nan')]}):
            with self.assertRaises(ValueError):
                canonical_selection(selection)

    def test_runner_passes_selected_model_to_evaluation(self):
        from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH
        from orienteering.pipeline.runner import run_experiment
        settings = load_settings(DEFAULT_SETTINGS_PATH)
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            settings['paths']['model'] = str(temp / 'gat_model.pt')
            settings['paths']['scenario_manifest'] = str(temp / 'manifest.json')
            (temp / 'manifest.json').write_text(json.dumps({'kind': 'test', 'training': [], 'testing': []}))
            named = checkpoint_path(temp, self.selection)
            named.touch()
            with patch('orienteering.pipeline.runner.load_settings', return_value=settings), \
                 patch('orienteering.pipeline.runner.validate_manifest'), \
                 patch('orienteering.pipeline.runner._load_scenarios', return_value=[]), \
                 patch('orienteering.pipeline.runner._load_solved_instances', return_value=[]), \
                 patch('orienteering.pipeline.evaluation._persist_evaluation') as evaluate:
                run_experiment(stages=['evaluate'], model_selection=self.selection)
                self.assertEqual(evaluate.call_args.args[3], named)


if __name__ == '__main__':
    unittest.main()
