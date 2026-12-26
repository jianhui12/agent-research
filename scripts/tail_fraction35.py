"""Exact rational counterexamples independent of the DAV posterior."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict

def law(a):
    out=defaultdict(F)
    for b in product((0,1),repeat=3):
        mass=F(1)
        for p,k in zip(a,b):
            mass*=p if k else 1-p
        out[sum(w*k for w,k in zip((5,9,13),b))]+=mass
    return out

def mix(a,b,p):
    return {k:(1-p)*a[k]+p*b[k] for k in a}

def cvar(a):
    rest=F(1,10)
    total=0
    assert sum(a.values())==1
    for k in sorted(a,reverse=True):
        mass=min(rest,a[k])
        total+=mass*k
        rest-=mass
    assert not rest
    return 10*total

def exact(percent):
    p=F(percent,100)
    x=F(1,10)
    old=law((x*x,x,p))
    new=mix(law((x,x,0)),law((x,1,p)),p)
    delta=sum(t*(old[t]-new[t]) for t in old)+F(1,100)
    failure=old[0]-new[0]
    assert delta==p*(F(49,10)-13*p)-F(44,100)
    assert failure==F(81,1000)*(1-p)
    return old,new,delta,failure,cvar(old),cvar(new)

if __name__=="__main__":
    for p in (5,10,15,18,20,22,25,30,32,35):
        a,b,g,f,u,v=exact(p)
        assert (g<0 and f>0 and u>v)==(p in (5,10))
        print(p,*[float(x) for x in (g,f,u,v)])
    assert cvar({0:F(1,2),10:F(1,2)})==10
    assert cvar({0:F(98,100),100:F(2,100)})==20
    assert F(1,10)+F(1,10)*(F(1,10)+F(1,2))<F(1,10)*5
