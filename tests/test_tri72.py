from types import SimpleNamespace as NS
import numpy as np
from dav.pair_v0972 import restrict,drift


def test_do_not_factor_out_success_of_old_versions():
    p=np.zeros((2,2,2))
    p[0,0,0]=p[1,1,1]=.5
    w=restrict(("a","b","c"),p,("b","c"),{"a","c"})
    assert np.allclose(w,[.5,0.,0.,0.])
    assert p.sum()==1
    assert np.allclose(restrict(("a","b","c"),p,("a","b","c"),{"b"}),p.flatten()*[1,1,0,0,1,1,0,0])


def test_repair_can_credit_a_previous_debit():
    a=NS(old=np.array([0.,20.]),ok=np.array([[1.,.9],[0.,.8]]),
         change=np.array([[0.,-2.],[0.,16.]]))
    assert np.allclose(drift(a,np.array([.25,.25]),1),[-.175,-3.5])
