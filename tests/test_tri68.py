import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0968 import terms,ledger


def test_coupled_stop_and_conditional_amount():
    a=NS(old=np.array([0.,20.]),mass=np.array([.75,.25]),
         ok=np.array([[1.,.9],[0.,.8]]),mask=np.eye(2),
         change=np.array([[0.,-2.],[0.,16.]]),increase=np.array([[0.,2.],[0.,0.]]))
    assert np.allclose(ledger(a,1),[.075,1.5,.2,2.5,1.5])
    assert np.allclose(terms(a,0,a.mass),0)
    assert np.allclose(terms(a,1,a.mass*np.array([0.,1.])),[0,0,.2,4.])
