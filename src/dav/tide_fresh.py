"""以证据生成时点校正，使用一轮一个预告最迟放行时点。"""
from math import log1p, log
from functools import lru_cache
from .tide_cal import matched


@lru_cache(maxsize=4096)
def stake(u,v,d,slack=0.):
    """未知配对依赖下最大化最坏预测对数增长。"""
    if not (0<=u<=1 and 0<=v<=1 and 0<=d<=1 and 0<=slack<=1):
        raise ValueError("forecast")
    if d*(u-slack)<=v:
        return 0.
    z=max(0.,u+v-1)
    atoms=[(1-u-v+z,-d*slack),(u-z,d*(1-slack)),(v-z,-1-d*slack),
           (z,d*(1-slack)-1)]
    a,b=0.,(1-1e-8)/(1+d*slack)
    for _ in range(40):
        m=(a+b)/2
        if sum(p*x/(1+m*x) for p,x in atoms)>0:
            a=m
        else:
            b=m
    return a


def hazard(stamp,expiry,rise=.00016,tau=.10):
    if stamp>expiry or rise<0 or not 0<tau<=1:
        raise ValueError("age")
    return max(0.,tau-rise*(expiry-stamp))


class Ticket:
    def __init__(self,j,k,start,horizon=296,rise=.00016,mode="timed",known=.75):
        if min(j,k)<1 or start<0 or horizon<=0 or mode not in ("timed","raw","fixed","constant"):
            raise ValueError("attempt")
        self.start,self.end=start,start+horizon
        self.mode,self.rise,self.known=mode,rise,known
        self.log_e=log(.02)-log(j*(j+1))+log(.7)+(k-1)*log(.3)
        self.last=start-1
        self.open=False

    def add(self,t,stamp,y,c):
        if self.open or not self.start<=stamp<=t<=self.end or stamp<=self.last:
            raise ValueError("expired, duplicate or unordered")
        self.last=stamp
        d=hazard(stamp,self.end,self.rise if self.mode!="raw" else 0.)
        if self.mode=="constant":
            q=d*self.known
            a=min(.005,q)
            factor=(a/q if y and q else (1-a)/(1-q))
        else:
            b=.92 if self.mode=="fixed" else stake(.9,.005,d)
            factor=matched(y,c,d,b)
        self.log_e+=log(factor)
        self.open=self.log_e>=0.
        return self.open
