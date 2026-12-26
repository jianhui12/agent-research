from types import SimpleNamespace as NS
import numpy as np
import networkx as nx
from dav.coupled_terminal import healthy,configurations,Frontier


def test_subset_transform_and_nested_commits():
    assert np.allclose(healthy(np.array([.1,.2,.3,.4]),2),[1.,.4,.3,.1])
    l=NS(cover=[set(),{1,2},{2}],pc=[0.,.6,.8])
    f=dict(configurations(l,(1,),(2,)))
    assert np.isclose(f[frozenset([1,2])],.6)
    assert np.isclose(f[frozenset([2])],.2)
    assert not f.get(frozenset([1]),0)


def test_shared_intrinsic_and_private_edges():
    # Replace u and y vs y only. u_new is always wrong, u_old is
    # wrong half the time. y intrinsic shared, transmissions private.
    def graph(both):
        x=nx.DiGraph()
        x.add_edge("uu" if both else "u","yy",propagation_prob=.5)
        return NS(graph=x,versions={k:NS(node_id=k[0],intrinsic_error_prob=p)
                    for k,p in [("u",.5),("y",.2),("uu",1.),("yy",.2)]},
            logical_nodes={k:NS(current_version_id=k+k) for k in "uy"})
    law=NS(axes=("u","y"),mass=np.array([.5,0,.5,0]),
        cover=[set(),{"u","y"},{"y"}],pc=[0,1,1],targets={"y":"y"},
        outcomes={1:graph(True),2:graph(False)})
    f=Frontier(law,(1,),(2,))
    while f.jobs:
        lo,hi=f.limits(.4,.6)
        assert lo-1e-9<=.1<=hi+1e-9
        f.step(next(iter(f.jobs)))
    assert np.isclose(f.done,.3)
    assert np.allclose(f.limits(.4,.6),[.1,.1])
