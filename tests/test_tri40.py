import numpy as np
from dav.pair_v0940 import adjusted


def test_exposure_is_weighted_once_per_observation():
    g=np.array([[0.,6.,4.6],[0.,2.,3.2]])
    h=adjusted(g,[0,1,0],.25)
    assert np.allclose(h.mean(0),[0,3.75,3.9])
    assert np.isclose(h.max(1).mean()-.6,3.875)
    assert np.isclose(g.max(1).mean()-.6,4)
