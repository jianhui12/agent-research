import networkx as nx
import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0966 import integrate
from dav.coupled_terminal import Frontier


def fixture(r,s,h):
    def graph(both):
        x=nx.DiGraph()
        x.add_edge("uu" if both else "u","yy",propagation_prob=r)
        x.add_edge("yy","zz",propagation_prob=s)
        return NS(graph=x,versions={k:NS(node_id=k[0],intrinsic_error_prob=p)
            for k,p in [("u",.5),("y",.2),("z",.1),("uu",h),("yy",.2),("zz",.1)]},
            logical_nodes={k:NS(current_version_id=k+k) for k in "uyz"})
    return NS(axes=("u","y","z"),mass=np.array([.3,0,0,0,.7,0,0,0]),
        cover=[set(),{"u","y","z"},{"y","z"}],pc=[0,1,1],targets={"z":"z"},
        outcomes={1:graph(True),2:graph(False)})


def test_against_forward_and_reverse():
    for r in (0.,.3,1.):
        for s in (0.,.8,1.):
            for h in (0.,.4,1.):
                law=fixture(r,s,h)
                # Direct forward enumeration, conditional on the shared z edge.
                truth=.9*((1-s)+s*.8*(1-h*r)*(1-.7*r))
                f=Frontier(law,(1,),(2,))
                while f.jobs:
                    f.step(next(iter(f.jobs)))
                assert np.isclose(f.done,truth)
                for k in range(4):
                    lo,hi,n=integrate(law,1,2,k)
                    assert n<=k and lo-1e-9<=truth<=hi+1e-9
                assert np.isclose(lo,hi)
