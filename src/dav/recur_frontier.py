"""分布给定时，在逐路径硬约束内求最小平均损失。所有代价用整数。"""
from functools import lru_cache
from fractions import Fraction
import json
from .recur_exact import _certificate, Robust


def pack(u,z,terms):
    r={(b,d,m) for b,d,m in terms if b>=int(z!=1) and d>0 and m<u}
    return tuple(sorted(x for x in r if not any(y!=x and y[0]>=x[0] and
                           y[1]>=x[1] and y[2]<=x[2] for y in r)))


def after(u,z,fam,v,y):
    r=[]
    for b,d,m in fam:
        if z!=1 and not y:
            r.append((b,d,m))
        r.append((b-int(z!=1),d-y,m-v))
    return pack(u-v,y,r)


def allowed(u,k,z,fam,v):
    if not 0<=v<=u or k<=0 or any(d>k or m<v for b,d,m in fam):
        return False
    sub=after(u,z,fam,v,0)
    return _certificate(u-v+k-1,k-1,((b,d+m,m) for b,d,m in sub)) is not None


@lru_cache(None)
def weights(n,z):
    # z=2 首单平稳；否则上一份核实的真实位。代价整数单位 1/(a*8**n)。
    a,p=(3,1) if z==2 else (1,z)
    cost=0
    opts=[]
    for v in range(n+1):
        p=a+5*p
        a*=8
        opts.append((cost*8**(n-v),a-p,p))
        cost=cost*8+p
    return tuple(opts)


@lru_cache(None)
def relaxed(u,k,z):
    if not k:
        return weights(u,z)[-1][0],u
    return min((c+p*relaxed(u-v,k-1,0)[0]+q*relaxed(u-v,k-1,1)[0],v)
               for v,(c,p,q) in enumerate(weights(u+k,z)[:u+1]))


@lru_cache(None)
def ranking(u,k,z):
    return sorted((c+p*relaxed(u-v,k-1,0)[0]+q*relaxed(u-v,k-1,1)[0],v)
                  for v,(c,p,q) in enumerate(weights(u+k,z)[:u+1]))


@lru_cache(maxsize=250000)
def value(u,k,z,fam):
    if not fam or not k:
        if fam and not k:
            raise ValueError("unsafe leaf")
        return relaxed(u,k,z)
    best=None
    for lower,v in ranking(u,k,z):
        if best is not None and lower>=best[0]:
            break
        if not allowed(u,k,z,fam,v):
            continue
        cost,p,q=weights(u+k,z)[v]
        for y,prob in ((0,p),(1,q)):
            cost+=prob*value(u-v,k-1,y,after(u,z,fam,v,y))[0]
        if best is None or cost<best[0]:
            best=cost,v
    if best is None:
        raise ValueError("infeasible constraints")
    return best


def terms(n,k,b,l,mode):
    a=Robust(n,k,b,l)
    if mode=="free":
        return ()
    if mode=="curve":
        targets=a.curve
    elif isinstance(mode,int):
        targets=tuple(m+a.regret+mode for m in a.best)
    else:
        raise ValueError("objective")
    return pack(n-k,2,((j,l-m,m) for j,m in enumerate(targets,1)))


def online(feedback,k=24,b=8,l=16,mode=0):
    n=len(feedback)
    f=terms(n,k,b,l,mode)
    u,z=n-k,2
    a=[]
    while k:
        v=value(u,k,z,f)[1]
        a.extend([False]*v)
        y=feedback[len(a)]
        if type(y) not in (int,bool) or y not in (0,1):
            raise ValueError("binary only")
        y=int(y)
        f=after(u,z,f,v,y)
        a.append(True)
        u,k,z=u-v,k-1,y
    return a+[False]*u


def report():
    data={}
    n,k=48,24
    for mode in ("free",0,"curve",1,2):
        f=terms(n,k,8,16,mode)
        total,v=value(n-k,k,2,f)
        x=Fraction(total,3*8**n)
        data[str(mode)]=dict(expectation=str(x),decimal=float(x),first=v,
                             prefix=[i+1 for i,t in enumerate(online([0]*n,mode=mode)) if t])
    return data


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,separators=(",",":")))
