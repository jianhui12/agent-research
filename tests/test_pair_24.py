import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0924 import scan,contract
from dav.pair_moments import Menu


def binary(seed):
    rng=np.random.default_rng(seed)
    vs=[4,2,0,3]
    axes=[0,1,2,3,4,5]
    versions=[NS(verify_cost=1+i%3,verifier_sensitivity=rng.random(),
                 verifier_specificity=rng.random()) for i in axes]
    s=NS(graph=NS(versions=versions),budgets=NS(verification_remaining=4))
    law=NS(c=NS(lambda_v=.03),old=np.zeros(64),g=rng.normal(size=(64,4)),
        mass=rng.dirichlet(np.ones(64)),sources=list(range(4)),axes=axes,test={})
    law.g[:,0]=0
    for i in vs:
        v=versions[i]
        law.test[i]=np.where(np.arange(64)>>(5-i)&1,v.verifier_sensitivity,1-v.verifier_specificity)
    return Menu(s,law,vs)


def test_omitted_reordered():
    for seed in range(50):
        m=binary(seed)
        i,j=np.where(~np.eye(m.n,dtype=bool))
        assert np.allclose(contract(m)[i,j],m.moment(i,j),rtol=0,atol=1e-12)
        assert scan(m)[1:]==m.exact()[1:]
