import numpy as np
import pytest
from dav.pair_moments import Menu
from dav.pair_v0927 import solve,values,levels,spectrum
from test_pair_24 import binary
from test_pair_25 import example


def brute(m,depth):
    def node(w,left,budget,rem,root=False):
        base=(w@m.law.g).max()
        options=[]
        if rem:
            for i in left:
                if m.cost[i]>budget:
                    continue
                p=m.f[:,i]
                rest=left-{i}
                v=sum(node(w*r,rest,budget-m.cost[i],rem-1) for r in [p,1-p])
                options.append(v-w.sum()*m.fee[i])
        return options if root else max([base]+options)
    return node(m.law.mass,set(range(m.n)),m.s.budgets.verification_remaining,depth,True)


def test_trees():
    for seed in range(24):
        m=binary(seed)
        for d in (1,2,3):
            got=values(m,spectrum(m),levels(m,d))
            assert np.allclose(got,brute(m,d),atol=1e-10,rtol=0)
        assert solve(m,2)[1:]==m.exact()[1:]


def copies(n,c,f):
    x=example(.2,c,f,n)
    law=x.law
    law.axes=list(range(n))
    law.mass=np.zeros(1<<n)
    law.mass[0],law.mass[-1]=.8,.2
    law.old=np.zeros(1<<n)
    law.g=np.zeros((1<<n,2))
    law.g[0,1],law.g[-1,1]=-c,1-c
    law.test=[]
    for i,v in enumerate(x.s.graph.versions):
        v.verifier_sensitivity=v.verifier_specificity=.8
        law.test.append(np.where(np.arange(1<<n)>>(n-i-1)&1,.8,.2))
    return Menu(x.s,law,list(range(n)))


def test_triple_only():
    m=copies(3,.9,.0005)
    assert m.exact()[0]==pytest.approx(0)
    assert solve(m,3)[0]==pytest.approx(.00374)
