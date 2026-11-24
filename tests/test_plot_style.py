import unittest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from orienteering.plotting.style import plot_style, node_label_size, font_sizes
from orienteering.plotting.routes import plot_instance
from orienteering.plotting.routes import _draw_nodes
from orienteering.instances.data import Instance
from orienteering.plotting.commands import _instance_plot_title
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path


class PlotStyleTests(unittest.TestCase):
    def test_defaults_and_scope(self):
        before=matplotlib.rcParams.copy()
        @plot_style
        def render(settings):
            fig,ax=plt.subplots()
            ax.set_title('Title');ax.set_xlabel('X');ax.set_ylabel('Y')
            ax.plot([0,1],[0,1],label='Legend');ax.legend()
            self.assertEqual(ax.title.get_fontsize(),16)
            self.assertEqual(ax.xaxis.label.get_fontsize(),14)
            self.assertEqual(ax.get_xticklabels()[0].get_fontsize(),12)
            self.assertEqual(ax.get_legend().get_texts()[0].get_fontsize(),11)
            self.assertEqual(node_label_size(),10)
            plt.close(fig)
        render({'plotting':{}})
        self.assertEqual(matplotlib.rcParams['axes.titlesize'],before['axes.titlesize'])

    def test_overrides_and_node_labels(self):
        @plot_style
        def render(settings):
            i=Instance(vertices={1:(0,0),2:(1,0)},scores={1:0,2:0},source=1,sink=2,budget=10)
            def save(fig,*args,**kwargs):
                self.assertEqual(fig.axes[0].title.get_fontsize(),20)
                self.assertTrue(all(t.get_fontsize()==9 for t in fig.axes[0].texts if t.get_text()))
            with TemporaryDirectory() as temp,patch('matplotlib.figure.Figure.savefig',save):
                plot_instance(i,Path(temp)/'unit.png',[1,2],runtime_seconds=1)
        render({'plotting':{'font_sizes':{'title':20,'node_label':9}}})

    def test_invalid_sizes(self):
        for values in ({'title':0},{'title':float('nan')},{'unknown':12},{'title':True}):
            with self.assertRaises(ValueError):font_sizes({'plotting':{'font_sizes':values}})

    def test_node_labels_can_be_hidden(self):
        instance = Instance(vertices={1:(0,0),2:(1,0)},scores={1:0,2:0},source=1,sink=2,budget=10)
        figure, axes = plt.subplots()
        _draw_nodes(instance, axes, show_node_labels=False)
        self.assertEqual(len(axes.texts), 0)
        plt.close(figure)

    def test_instance_plot_uses_y_bounds_for_both_axes(self):
        instance = Instance(
            vertices={1:(0,-2),2:(10,4),3:(5,0)},
            scores={1:0,2:1,3:0},source=1,sink=2,budget=20,
        )
        observed = {}
        def save(figure,*args,**kwargs):
            axes = figure.axes[0]
            observed['xlim'] = axes.get_xlim()
            observed['ylim'] = axes.get_ylim()
        with TemporaryDirectory() as temp, patch('matplotlib.figure.Figure.savefig',save):
            plot_instance(instance,Path(temp)/'bounds.png')
        self.assertEqual(observed['xlim'], observed['ylim'])

    def test_instance_title_includes_node_count_budget_and_index(self):
        instance = Instance(
            vertices={1:(0,0),2:(1,0)},scores={1:0,2:0},
            source=1,sink=2,budget=200,
        )
        title = _instance_plot_title('test_n2_tmax_2_0001', instance)
        self.assertEqual(title, 'N=2, tmax=200, ID=0001')
        observed = {}
        def save(figure,*args,**kwargs):
            observed['title'] = figure.axes[0].get_title()
        with TemporaryDirectory() as temp, patch('matplotlib.figure.Figure.savefig',save):
            plot_instance(instance,Path(temp)/'title.png',[1,2],title=title,runtime_seconds=1.5)
        self.assertEqual(observed['title'], 'N=2, tmax=200, ID=0001\nTotal score: 0.00  Runtime: 1.500 s')
