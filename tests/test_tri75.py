import numpy as np
from dav.pair_v0975 import allocate


def test_fair_transfer_different_shortages():
    q=np.array([.1,.9])
    b=np.array([.05,1.])
    r=np.array([[.4,.1],[.01,1.05]])
    d=allocate(q,b,r)
    assert np.allclose(q@d,0)
    assert np.all(b-d>=r-1e-10)
    assert np.allclose(b-d[0],[.4,.55])


def test_cannot_borrow_future_credit_or_from_impossible_label():
    r=np.array([[-.1,0.],[.2,0.]])
    for q in (np.array([.5,.5]),np.array([1.,0.])):
        assert not allocate(q,np.array([.05,1.]),r).any()


def test_balanced_random_cases():
    rng=np.random.default_rng(72)
    for _ in range(256):
        q=rng.dirichlet([2,2])
        b=rng.random(2)
        r=rng.uniform(-.2,1.2,(2,2))
        d=allocate(q,b,r)
        assert np.allclose(q@d,0) and np.min(b-d)>=-1e-9
        if np.all(q@np.maximum(0,r)<=b):
            assert np.all(b-d>=r-1e-9)
