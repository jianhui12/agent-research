import networkx as nx
import numpy as np
from dav.pair_v0965 import attenuation


def test_harris_shared_suffix_and_irrelevant_leak():
    g=nx.DiGraph()
    g.add_nodes_from(range(6))
    for a,b,r in [(0,1,1.),(0,2,1.),(1,3,.5),(2,3,.5),(3,4,.5)]:
        g.add_edge(a,b,propagation_prob=r)
    z=attenuation(g,{4},set(g),{0:np.array([.5,1.]),4:.5,5:.1})
    assert np.allclose(z[0],[25/32,1])
    assert np.isclose(z[4],.5) and np.isclose(z[5],1.)
    assert .5<z[0][0]<1.-.5*(3/8)
