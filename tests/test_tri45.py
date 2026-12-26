import numpy as np
from dav.pair_v0945 import adverse


def test_marginals_do_not_determine_adverse_increments():
    x=np.array([0.,20.])
    for q,goal in [(np.eye(2)/2,[0.,0.]),(np.eye(2)[::-1]/2,[20.,0.])]:
        a=adverse(q,x[:,None],x[None,:],(1,),q.sum(1))
        assert np.allclose(a,goal)
    assert np.all(adverse(np.zeros((2,2)),x[:,None],x[None,:],(1,),np.zeros(2))==0)
