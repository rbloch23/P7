import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings
from orienteering.model.pruning import chord_analysis, prune_vertices
from orienteering.instances.data import Instance
from orienteering.core.config import load_settings, DEFAULT_SETTINGS_PATH

class UnweightedChordTests(unittest.TestCase):
    def test_signed_distance_and_removed_weight_options(self):
        x=[0,.25,.5,.75,1];y=[0,.5,.5,.5,1]
        a=chord_analysis(x,y)
        b=chord_analysis(x,y,{'enabled':True,'strength':100,'exponent':5,'function':'power'})
        self.assertEqual(a['distances'],b['distances'])
        self.assertAlmostEqual(a['distances'][1],.25/math.sqrt(2))
        self.assertLess(a['distances'][3],0)

    def test_pruning_call_and_no_positive_peak(self):
        i=Instance(vertices={1:(0,0),2:(1,1),3:(2,0)},scores={1:0,2:1,3:0},source=1,sink=3,budget=10)
        result,removed=prune_vertices(i,{1:1,2:.2,3:1},method='elbow',peak_options={'peak_selection':'global_max'})
        self.assertIn(1,result.vertices);self.assertIn(3,result.vertices)
        a=chord_analysis([0,.25,.5,.75,1],[0,.1,.2,.5,1])
        self.assertIsNone(a['elbow_index'])

    def test_legacy_settings_migrate_peak_controls(self):
        config=json.loads(Path(DEFAULT_SETTINGS_PATH).read_text())
        config['evaluation']['pruning'].pop('peak_selection',None)
        config['evaluation']['pruning']['elbow_weighting']={'enabled':True,'strength':5,'peak_selection':'global_max'}
        with TemporaryDirectory() as temp:
            path=Path(temp)/'settings.json';path.write_text(json.dumps(config))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');settings=load_settings(path)
            self.assertTrue(caught)
            self.assertNotIn('elbow_weighting',settings['pruning'])
            self.assertEqual(settings['pruning']['peak_selection'],'global_max')
