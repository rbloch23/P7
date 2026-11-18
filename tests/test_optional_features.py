"""Run from project root: python /path/to/patch/test_optional_features.py ."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import math
import unittest
from orienteering.instances.data import Instance
from orienteering.model.graphs import graph_representation, create_training_dataset, FEATURE_NAMES
from orienteering.model.node_features import feature_config


class FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.instance = Instance(vertices={1:(0,0),2:(20,20),3:(21,20),4:(90,90),5:(100,0)},
                                 scores={1:0,2:10,3:10,4:10,5:0},source=1,sink=5,budget=200)

    def config(self, reward, slack):
        return {'neighbour_reward':{'enabled':reward,'scales':[.05,.15,.3]},
                'budget_slack':{'enabled':slack}}

    def test_all_toggle_combinations(self):
        baseline=graph_representation(self.instance,[])
        self.assertEqual(baseline['feature_names'],FEATURE_NAMES)
        for reward in (False,True):
            for slack in (False,True):
                config=self.config(reward,slack)
                self.assertEqual(feature_config(config),feature_config(feature_config(config)))
                graph=graph_representation(self.instance,[],feature_settings=config)
                self.assertEqual(len(graph['feature_names']),10+3*reward+slack)
                for before,after in zip(baseline['features'],graph['features']):
                    self.assertEqual(before,after[:10])
                    self.assertTrue(all(math.isfinite(x) for x in after))

    def test_cluster_and_self_exclusion(self):
        graph=graph_representation(self.instance,[],feature_settings=self.config(True,False))
        # Cluster neighbours receive more short-scale reward context than isolated node 4.
        self.assertGreater(graph['features'][1][10],graph['features'][3][10])
        expected=sum(math.exp(-.5*(math.dist(self.instance.vertices[2],self.instance.vertices[j])/5)**2)
                     for j in (3,4))
        self.assertAlmostEqual(graph['features'][1][10],expected)

    def test_budget_slack(self):
        graph=graph_representation(self.instance,[],feature_settings=self.config(False,True))
        self.assertAlmostEqual(graph['features'][0][-1],.5)
        i=Instance(vertices=self.instance.vertices,scores=self.instance.scores,source=1,sink=5,budget=100)
        graph=graph_representation(i,[],feature_settings=self.config(False,True))
        self.assertLess(graph['features'][3][-1],0)

    def test_scale_invariance(self):
        i=self.instance
        larger=Instance(vertices={n:(2*x,2*y) for n,(x,y) in i.vertices.items()},
                        scores=i.scores,source=i.source,sink=i.sink,budget=i.budget*2)
        a=graph_representation(i,[],map_size=100,feature_settings=self.config(True,True))
        b=graph_representation(larger,[],map_size=200,feature_settings=self.config(True,True))
        self.assertEqual(a['features'],b['features'])

    def test_dataset_uses_features(self):
        rows=[{'instance_id':'unit','instance_object':self.instance,
               'exact':{'route':[1,2,3,5],'score':20}}]
        examples=create_training_dataset(rows,'exact',1,feature_settings=self.config(True,True))
        self.assertEqual(len(examples[0]['features'][0]),14)
        self.assertEqual(examples[0]['labels'],[1,1,1,0,1])

    def test_zero_rewards_and_invalid_settings(self):
        i=self.instance
        zero=Instance(vertices=i.vertices,scores={n:0 for n in i.vertices},source=1,sink=5,budget=200)
        graph=graph_representation(zero,[],feature_settings=self.config(True,False))
        self.assertTrue(all(row[10:]==[0,0,0] for row in graph['features']))
        for config in ({'budget_slack':{'enabled':1}},
                       {'neighbour_reward':{'enabled':True,'scales':[0]}},
                       {'neighbour_reward':{'enabled':True,'scales':[]}}):
            with self.assertRaises(ValueError):feature_config(config)


if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
