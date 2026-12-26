from types import SimpleNamespace
import numpy as np
from dav.pair_v0939 import Direct
from dav.pair_v0938 import backup


def test_direct_only_keeps_old_signal_choice():
    side=np.array([[[0.,3.,3.,4.],[0.,-1.,-1.,-1.]]])
    M=np.vstack([np.eye(4),[0,1,1,0]])
    m=SimpleNamespace(law=SimpleNamespace(mask=M),side=side,d=side.sum(1)[0],
                      fee=np.array([.25]),single=np.array([3.75]))
    d,v=Direct(None,100).scores(m)
    assert v[0]<max(d)==4<backup(m,M)[1][0]
