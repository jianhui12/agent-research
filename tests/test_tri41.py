import numpy as np
from dav.pair_v0941 import alternative


def test_switch_only_inside_exposure_allowance():
    def pick(x):
        return alternative(np.array([0.,4.,x]),[(),(1,),(2,)],[0,1,0],
                           [set(),{1,2,3},{2}],.25)
    assert pick(3.9)==pick(3.75)==2 and pick(3.74)==1
