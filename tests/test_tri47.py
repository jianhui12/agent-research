from types import SimpleNamespace as NS
import numpy as np
from dav.pair_v0947 import pick,options


def test_constrained_tie_and_positive_floor():
    assert pick(np.array([4,3,1]),np.array([5,1,0]),4)==1
    assert pick(np.array([4,3,2]),np.array([5,1,1]),4)==1


def test_joint_weighted_branch_cartesian_product():
    law=NS(mass=np.array([.5,.5]),damage=np.array([[0.,1.],[0.,3.]]),
           wide=[0.,2.],mask=np.eye(2),c=NS(lambda_r=.25))
    m=NS(d=np.array([0.,1.]),side=np.array([[[0.,2.],[0.,-1.]]]),
         f=np.array([[1.],[0.]]),fee=np.array([.25]))
    q,r=options(m,law)
    assert np.allclose(q,[0,1,-.25,-1.25,1.75,.75])
    assert np.allclose(r,[0,2.5,0,1.75,.75,2.5])
    assert pick(q,r,1.75)==4
    m.side=m.side[:0]
    m.f=m.f[:,:0]
    m.fee=m.fee[:0]
    assert options(m,law)[0].tolist()==[0,1]
