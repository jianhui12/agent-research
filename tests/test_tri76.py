import numpy as np
from dav.pair_v0975 import allocate
from dav.pair_v0976 import paired


def test_relinquish_a_branch_to_keep_the_other():
    q=np.array([.1,.9])
    g=np.array([[0.,1.,0.],[0.,.9,.81]])
    r=np.array([[[0.,0.],[.4,0.],[0.,0.]],[[0.,0.],[.02,0.],[.01,0.]]])
    b=np.array([.05,1.])
    ids=paired(q,g,r,b)
    assert list(ids)==[1,2]
    needs=r[np.arange(2),ids]
    assert np.all(b-allocate(q,b,needs)>=needs-1e-10)


def test_joint_matches_simple_enumeration():
    rng=np.random.default_rng(76)
    for _ in range(160):
        q=rng.dirichlet([1.,2.])
        g=rng.normal(size=(2,5))
        r=rng.uniform(-.1,.8,size=(2,5,2))
        b=rng.random(2)
        g[:,0]=r[:,0,0]=r[:,0,1]=0.
        ids=paired(q,g,r,b)
        brute=max(g[0,i]+g[1,j] for i in range(5) for j in range(5)
                  if np.all(q@np.maximum([r[0,i],r[1,j]],0.)<=b))
        assert np.isclose(g[0,ids[0]]+g[1,ids[1]],brute)
