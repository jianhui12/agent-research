from math import comb, floor
import pytest
from dav.renew_bound import limit
from dav.relay_ident import necessary


def miss(n,x,r,k):
    return sum(comb(x,i)*comb(n-x,k-i)/comb(n,k)*(1-r)**i for i in range(min(k,x)+1))


@pytest.mark.parametrize("h, x, target", [(48,930,364.66116459),(700,314,388.62753908)])
def test_joint_threshold(h,x,target):
    n=8192
    assert floor(limit(n+h)-h)+1 == x
    v=[1.]
    k=0
    f=1.
    power=.98*.5*.90
    goal=.03/power
    while f>goal:
        prev=f
        w=[0.]*(k+2)
        for i,prob in enumerate(v):
            w[i]+=prob*(n-x-k+i)/(n-k)
            w[i+1]+=prob*(x-i)*.15/(n-k)
        k+=1
        v=w
        f=sum(v)
        assert f == pytest.approx(miss(n,x,.85,k))
    historical=power*(k-1+(prev-goal)/(prev-f))
    current=8*.5*.98*necessary(8)["samples"]
    assert current<384 and historical<384
    assert historical+current == pytest.approx(target)


def test_convex_miss():
    for x in range(1,30):
        f=[miss(30,x,.85,k) for k in range(31)]
        assert all(a+1e-12>=b and a+c>=2*b-1e-12 for a,b,c in zip(f,f[1:],f[2:]))
