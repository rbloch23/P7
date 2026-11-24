import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from orienteering.analysis.grasp import _run_grasp_analysis_stage
from orienteering.instances.data import Instance


class GraspAnalysisFolderTests(unittest.TestCase):
    def test_analysis_and_test_write_one_plot_for_multiple_folder_groups(self):
        scenarios = [
            ('small', Instance(
                vertices={1: (0.0, 0.0), 2: (1.0, 0.0)},
                scores={1: 0.0, 2: 0.0}, source=1, sink=2, budget=200.0,
            )),
            ('large', Instance(
                vertices={1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0)},
                scores={1: 0.0, 2: 1.0, 3: 0.0}, source=1, sink=3, budget=250.0,
            )),
        ]
        records = [
            {'instance_id': 'small', 'path': '/inputs/tmax_2/n_2/small.txt'},
            {'instance_id': 'large', 'path': '/inputs/tmax_2.5/n_3/large.txt'},
        ]
        settings = {
            'grasp_analysis': {'split': 'training', 'iterations': [1], 'k_values': [1]},
            'grasp': {'iterations': 1, 'alpha': 0.2, 'k': 1, 'seed': 4},
            'scenario': {'map_size': 100.0},
        }
        solution = {'route': [1, 2], 'score': 1.0, 'iteration': 1}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for visited_points_only, expected_name in (
                (False, 'grasp_iteration_analysis.png'),
                (True, 'grasp_visited_points.png'),
            ):
                with self.subTest(visited_points_only=visited_points_only), \
                     patch('orienteering.instances.data.load_input', return_value=(records, scenarios)), \
                     patch('orienteering.analysis.grasp._load_solved_instances', return_value=[]), \
                     patch('orienteering.analysis.grasp.run_grasp_with_unique_solutions',
                           return_value=(None, None, None, [solution])):
                    paths = _run_grasp_analysis_stage(
                        settings, {}, root / 'results', root / 'plots',
                        visited_points_only=visited_points_only,
                    )
                self.assertEqual(len(paths), 1)
                self.assertEqual(paths[0].name, expected_name)
                kind = 'grasp_visited_points' if visited_points_only else 'grasp_iteration_analysis'
                analysis = json.loads(
                    (root / 'results' / kind / 'training' / 'analysis.json').read_text()
                )
                if visited_points_only:
                    self.assertEqual(analysis['instance_count'], 2)
                else:
                    self.assertEqual({row['instance_id'] for row in analysis['instances']},
                                     {'small', 'large'})


if __name__ == '__main__':
    unittest.main()
