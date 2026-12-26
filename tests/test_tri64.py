from types import SimpleNamespace as NS
import networkx as nx
import numpy as np
from dav.pair_v0964 import interval


def example():
    x=nx.DiGraph()
    x.add_edge("u","yy",propagation_prob=.5)
    g=NS(graph=x,versions={"y":NS(node_id="y")},
         logical_nodes={"y":NS(current_version_id="yy")})
    law=NS(axes=("u","y"),mass=np.array([.5,0,.5,0]),
        cover=[set(),{"u","y"},{"y"}],pc=[0,1,1],targets={"y":"y"},
        ok=np.array([[1.,.4,.8],[0.,.4,.8],[1.,.4,.4],[0.,.4,.4]]),
        outcomes={2:g})
    t=NS(b=(1,),a=(2,),p=.4,q=.6)
    return law,t


def test_all_old_leaks_blocked():
    law,t=example()
    assert np.allclose(interval(law,t),[0,.1])
    t.a=(2,3)
    assert interval(law,t) is None
