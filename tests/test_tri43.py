import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0943 import augment


def test_do_not_probe_replaced_version():
    law=NS(groups=[(),(1,),(2,),(3,),(1,2)],cover=[set(),{1},{2},{1,2,3}],
           mask=np.vstack((np.eye(4),[0,1,1,0])))
    m=NS(law=law,n=1,d=np.array([0.,2.,0.,3.]),fee=np.array([.25]),vs=[2],
         side=np.array([[[0.,1.,2.,1.5],[0.,1.,-2.,1.5]]]))
    assert augment(m,law.mask@m.d)[1]==3.75
    m.vs=[1]
    assert augment(m,law.mask@m.d)[1]==2.
