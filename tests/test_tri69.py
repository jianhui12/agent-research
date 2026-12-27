import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0969 import menus


def test_group_adjustment_weighted_before_max():
    law=NS(mask=np.array([[0.,0.,0.],[0,1,0],[0,0,1],[0,1,1]]),
           mass=np.array([.4,.6]),adjust=np.array([[2.],[-1.]]))
    m=NS(law=law,d=np.array([0.,1.,2.]),f=np.array([[1.],[0.]]),
         side=np.array([[[0,2.,3.],[0,-1.,-1.]]]))
    d,z=menus(m)
    assert np.allclose(d,[0,1,2,3.2])
    assert np.allclose(z[0,:,-1],[5.8,-2.6])
    assert np.allclose(z.sum(1),d)
