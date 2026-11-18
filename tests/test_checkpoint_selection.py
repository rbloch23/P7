"""Run with: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from orienteering.model.checkpoints import (
    canonical_selection, checkpoint_path, selection_from_examples,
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


    def test_invalid_parameters(self):
        for selection in ({'n': [50]}, {**self.selection, 'training_count': 0},
                          {**self.selection, 'n': [1.5]}, {**self.selection, 'tmax': [float('nan')]}):
            with self.assertRaises(ValueError):
                canonical_selection(selection)



if __name__ == '__main__':
    unittest.main()
