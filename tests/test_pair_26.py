import pytest
import numpy as np
from types import SimpleNamespace as NS
from dav.pair_moments import Menu
from dav.pair_v0926 import menus
from test_pair_25 import example
from test_pair_23 import random_menu


def test_cancel_only():
    m=example(.2,.6,.02)
    assert [a[0] for a in menus(m)]==pytest.approx([0,.0056,.0056])
    assert m.meta['positive']==1


def test_choose_by_label():
    g,a,b=np.indices((2,2,2)).reshape(3,8)
    t=np.where(g,b,a)
    law=NS(c=NS(lambda_v=.05),test=[g,a,b],mass=np.ones(8)/8,old=np.zeros(8),
           g=np.column_stack((np.zeros(8),t,1-t)),sources=[None,'yes','no'])
    s=NS(graph=NS(versions=[NS(verify_cost=1)]*3),budgets=NS(verification_remaining=2))
    m=Menu(s,law,[0,1,2])
    assert [a[0] for a in menus(m)]==pytest.approx([.7,.7,.9])
    assert m.meta['switch']==pytest.approx(.2)


def test_match_full():
    for i in range(30):
        m=random_menu(i)
        assert menus(m)[2]==m.exact()
