import numpy as np
import pytest
from types import SimpleNamespace as NS
from dav.pair_moments import Menu
from dav.pair_v0925 import protect


def example(p,c,f=.005,n=2):
    law=NS(mass=np.array([1-p,p]),old=np.arange(2),c=NS(lambda_v=f),
        g=np.array([[0,-c],[0,1-c]]),sources=[None,'T'],
        test=[np.array([.2,.8]) for _ in range(n)])
    s=NS(graph=NS(versions=[NS(verify_cost=1) for _ in range(n)]),
        budgets=NS(verification_remaining=n))
    return Menu(s,law,list(range(n)))


def test_cost_of_protection():
    m=example(.8,.4)
    assert m.v1[1]=='recover'
    assert m.exact()[0]==pytest.approx(.4254)
    assert protect(m)==m.v1
    assert m.meta['foregone']==pytest.approx(.0254)


def test_preserve_rescue():
    m=example(.2,.6)
    assert m.v1[1]=='stop'
    assert protect(m)[0]==pytest.approx(.0254)
    assert not m.meta
