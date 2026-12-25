import numpy as np
from types import SimpleNamespace as NS
from dav.pair_moments import Menu
from dav.pair_v0923 import different,upper,prune


def random_menu(seed,n=6):
    rng=np.random.default_rng(seed)
    vs=list(range(n))
    c=NS(lambda_v=.03)
    cost=rng.integers(1,4,n)
    s=NS(graph=NS(versions=[NS(verify_cost=x) for x in cost]),budgets=NS(verification_remaining=5))
    mass=rng.dirichlet(np.ones(32))
    g=rng.normal(size=(32,5))
    g[:,0]=0
    law=NS(c=c,test=rng.uniform(size=(n,32)),g=g,mass=mass,old=np.zeros(32),sources=list(range(5)))
    return Menu(s,law,vs)


def test_bound():
    for seed in range(100):
        m=random_menu(seed)
        i,j=np.where(m.allowed)
        exact=m.after(i,j,m.moment(i,j))
        assert np.all(upper(m,i,j)>=exact-1e-12)
        a=prune(m)
        b=m.exact()
        assert a[1:]==b[1:] and abs(a[0]-b[0])<1e-10


def test_distinct():
    a=np.array([[1.,4.,2.],[3.,3.,0.]])
    assert np.allclose(different(a,a),[6.,6.])
    assert np.isneginf(different(a[:,:1],a[:,:1])).all()
