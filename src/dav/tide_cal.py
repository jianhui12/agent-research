"""已知错例的同时下界，以及未知灵敏度下的同轮对照。"""
from functools import lru_cache
import json
from math import log, log1p, exp, fsum

GRID=(.999,.975,.93,.85,.72,.55,.35,.15)


@lru_cache(maxsize=32000)
def lower(k,n,delta=.01):
    if not (type(n)==type(k)==int and 0<=k<=n and 0<delta<1):
        raise ValueError("counts or level")
    if k==0:
        return 0.
    scores=[k*log(r)+(n-k)*log1p(-r) for r in GRID]
    top=max(scores)
    threshold=top+log(fsum(exp(v-top) for v in scores)/len(scores))+log(delta)
    a,b=0.,k/n
    for _ in range(50):
        m=(a+b)/2
        if k*log(m)+(n-k)*log1p(-m) < threshold:
            a=m
        else:
            b=m
    return max(0., a-1e-12)


def identify(qlo,qhi,s,f):
    if not (0<=qlo<=qhi<=1 and 0<=s<=1 and 0<=f<=1):
        raise ValueError("invalid bounds")
    return (max(0.,(qlo-f)/(1-f)) if f<1 else 0.,
            min(1.,qhi/s) if s>0 else 1.)


def matched(y,control,risk=.10,stake=.92,slack=0.):
    if y not in (0,1) or control not in (0,1) or not (
            0<=risk<=1 and 0<=slack<=1 and 0<=stake<=1/(1+risk*slack)):
        raise ValueError("paired factor")
    return 1+stake*(risk*(control-slack)-y)


def crossings(p,n,delta):
    """固定参数下按尚未越界的二项路径递推首次越界概率。"""
    paths=[1.]
    lost=0.
    for t in range(1,n+1):
        vals=[0.]*(t+1)
        for k,w in enumerate(paths):
            vals[k]+=w*(1-p)
            vals[k+1]+=w*p
        for k,w in enumerate(vals):
            if lower(k,t,delta)>p:
                lost+=w
                vals[k]=0.
        paths=vals
    return lost


if __name__=="__main__":
    print(json.dumps(dict(crossing={str(p):crossings(p,160,.01)
                                     for p in (.05,.25,.50,.75,.85,.95,.99)},
                          examples=[[k,n,lower(k,n),identify(.08,.08,lower(k,n),.004)]
                                    for k,n in ((0,0),(23,24),(46,48),(91,96),(180,192))]),
                     sort_keys=True,separators=(",",":")))
