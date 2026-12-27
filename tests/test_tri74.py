import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0974 import branches,separate


def test_label_weights_are_not_conditioned_on_anchor():
    law=NS(old=np.array([0.,20.]),ok=np.array([[1.,.9],[0.,.8]]),
           change=np.array([[0.,-2.],[0.,16.]]),spends=[0.,1.],
           c=NS(lambda_r=.25),mass=np.array([.25,.75]))
    m=NS(f=np.array([[.2],[.8]]),law=law)
    q,g,r=branches(m,np.array([.25,0.]),0)
    assert np.allclose(q,[.65,.35])
    assert np.allclose(q@r[:,1,:],[.025,.5])
    best,ids=separate(q,g,r,[.05,1.])
    assert list(ids)==[1,0] and np.isclose(best,g[0,1])
    m.f[:]=0
    assert np.allclose(branches(m,np.array([.25,0.]),0)[0],[0.,1.])
