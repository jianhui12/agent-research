from dav.pair_v0957 import chance
import numpy as np


def test_one_draw_chance_is_largest_safe_probability():
    for u in np.linspace(0,1,101):
        a=chance(u,.05)
        assert 0<=a<=1 and u*a<=.05+1e-12
        assert a==1 or abs(u*a-.05)<1e-12
