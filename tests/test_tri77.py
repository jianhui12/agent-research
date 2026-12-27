import numpy as np
from types import SimpleNamespace as NS
from dav.pair_v0977 import rank
from dav.pair_v0975 import allocate


def test_uninformative_coin_vs_rare_success_and_ties():
    law=NS(old=np.array([0.,5.]),mass=np.array([.9,.1]),ok=np.array([[1.,.8],[0.,1.]]),
           change=np.array([[0.,-1.],[0.,5.]]),spends=[0.,0.],c=NS(lambda_r=.25))
    m=NS(f=np.array([[.5,0.,0.],[.5,1.,1.]]),n=3,law=law,fee=np.array([.1,.1,.1]))
    w=np.array([.9,0.])
    value,best=rank(m,w,0,[.05,1.])
    assert np.isclose(value,-.1) and np.isclose(best[0],.4) and best[1]==1
    assert rank(m,w,2,[.05,1.])[1][1]==2


def test_direct_enumeration_of_two_hidden_states_labels_and_commit():
    # A fresh binary target has error probability h on commit; rollback is identity.
    for p in (.1,.4,.9):
        for pc in (.3,.8,1.):
            for h in (.04,.2,.8):
                for sen in (.4,.95):
                    mass=np.array([1-p,p])
                    old=np.array([0.,5.])
                    post=(1-pc)*np.array([0.,1.])+pc*h
                    law=NS(old=old,mass=mass,ok=np.stack((1-old/5,1-post),axis=1),
                           change=np.stack((np.zeros(2),old-5*post),axis=1),
                           spends=[0.,1.],c=NS(lambda_r=.25))
                    m=NS(law=law,f=np.array([[.1,.5],[sen,.5]]),n=2,fee=np.array([.2,.2]))
                    b=np.array([.05,1.])
                    _,(g,i,q,ids,r)=rank(m,np.array([1-p,0.]),0,b)
                    delta=allocate(q,b,r)
                    assert np.all(b-delta>=r-1e-8)
                    value=-.2
                    lost=0.
                    for x in (0,1):
                        for y in (0,1):
                            prob=mass[x]*(m.f[x,i] if not y else 1-m.f[x,i])
                            if ids[y]:
                                value-=prob*.25
                                for z,ch in ((x,1-pc),(1,pc*h),(0,pc*(1-h))):
                                    value+=prob*ch*(x-z)*5
                                    lost+=prob*ch*(1-x)*z
                    assert np.isclose(g,value)
                    assert np.allclose(q@r,[lost,5*lost])
                    assert lost<=.05+1e-9
