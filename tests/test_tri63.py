import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0963 import split


def test_single_commit_conditional_reuse():
    law=NS(pc=[0,.5,.75],ok=np.array([[1.,.7,.85],[0.,.2,.6]]),
           mass=np.array([.5,.5]),cover=[set(),{1,2},{2}])
    assert np.allclose(split(law,1,2),[.225,.5])
    law.cover[1]={1}
    assert np.allclose(split(law,1,2),[(.7*.85+.2*.6)/2,0.])
