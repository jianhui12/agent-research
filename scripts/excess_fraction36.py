"""Exact arithmetic checks of excess ordering and mixture safety."""
from fractions import Fraction as F
from itertools import combinations_with_replacement,product
from tail_fraction35 import exact

def area(p,u):
    out=F(0)
    for loss in sorted(p,reverse=True):
        take=min(u,p[loss])
        out+=loss*take
        u-=take
    assert u==0
    return out

def knots(p):
    return {sum(v for x,v in p.items() if x>=t) for t in p}|{F(0)}

def excess(p,t):
    return sum(v*max(0,k-t) for k,v in p.items())

def safe(a,b,q,beta=F(1,10)):
    # Fixed trigger fraction, arbitrary shared background.
    left=max(0,1-(1-beta)/q)
    right=min(1,beta/q)
    return all(area(a,u)<=area(b,u) for u in knots(a)|knots(b)|{left,right} if left<=u<=right)

def verify():
    for p in (25,30,32,35):
        a,b,g,f,ca,cb=exact(p)
        diff=[excess(a,t)-excess(b,t) for t in sorted(a)]
        point=max(sum(a[x]-b[x] for x in a if x>=t) for t in a)
        assert g<0<f and ca<cb and point>0
        assert (max(diff)<=0)==(p==35)
        row=[safe(a,b,q) for q in (F(1,20),F(1,2),F(3,4),F(1))]
        assert row==[p==35,p>=30,True,True]
        if p==25:
            def mix(d):
                return {x:v/20+F(19,20)*(x==5) for x,v in d.items()}
            assert 10*(area(mix(a),F(1,10))-area(mix(b),F(1,10)))==F(213,1600)
        print(p,float(g),float(point),list(map(float,diff)),row)
    # Tight upper envelope by clipping one level into monotone bands.
    levels=[F(i,4) for i in range(5)]
    pool=[a[::-1] for a in combinations_with_replacement(levels,3)]
    count=0
    for lo,hi in product(pool,repeat=2):
        inside=[a for a in pool if all(l<=x<=u for x,l,u in zip(a,lo,hi))]
        for tau in levels:
            c=[min(u,max(l,tau)) for l,u in zip(lo,hi)]
            for a in inside:
                if sum(a)<=sum(c):
                    assert all(sum(a[i:])<=sum(c[i:]) for i in range(3))
                    count+=1
    print("checked",count)

if __name__=="__main__":
    verify()
