import numpy as np
from dav.pair_v0953 import correction


def test_credit_synergy_and_do_not_charge_harm_twice():
    ok=np.array([[0.,0.,0.,.6],[1.,.8,.75,.6]])
    M=np.vstack((np.eye(3),[0,1,1]))
    assert np.allclose(correction(ok,M,3),[[.6],[.05]])
    assert correction(ok[:,:3],M[:3],3).shape==(2,0)
