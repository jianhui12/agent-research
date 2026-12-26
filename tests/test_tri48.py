import numpy as np
from dav.pair_v0948 import bounds,success,OutcomeLaw


def test_shared_old_state_identifies_loss():
    p=np.array([0.,1.])
    mu=np.array([.5,.5])
    assert bounds(mu,p,1-p)==(.5,.5)
    assert bounds(mu,mu,mu)==(0.,.5)
    assert OutcomeLaw.interval(None,2,2)==(0.,0.)


def test_joint_zero_mass_and_multiple_new_targets():
    q=np.zeros((2,2,2))
    q[0,0,0]=.4
    q[0,1,0]=.6
    loss=np.array([[0.,5.],[15.,20.]])
    assert np.allclose(success(q,loss,(1,2),q.sum((1,2))),[.4,0.])
