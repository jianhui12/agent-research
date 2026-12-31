"""给定历史空间目标的最优单步增权，及当前探测期限的可达性。"""
from math import log,log1p
from functools import lru_cache
from .tide_fresh import hazard,stake
from .renew_bound import limit


def charge(n,k,s,h=144,p=.009):
    if not(0<=k<n and 0<s<=1 and 0<p<1 and h>=0):
        raise ValueError("design")
    x=limit(n+h)-h-k
    if x<=p: return 0.
    if n-k==s:
        return 4.
    return min(4.,max(0.,log(s*(x-p)/(p*(n-k-s)))))


@lru_cache(None)
def window(j,k):
    if j<1 or k<1: raise ValueError("ticket")
    target=log(j*(j+1)/.014)-(k-1)*log(.3)
    # 预期每位到访有 .8 份有效探测，期内预测检出 .83，候选报坏 .005。
    info=0.
    for age in range(8,421):
        d=hazard(0,age)
        b=stake(.9,.005,d)
        info+=.80*(.83*log1p(b*d)+.005*log1p(-b))
        if info>=target+.55:
            return age
    return 420


def possible(t,deadline,queued,log_e,room,lag=8):
    # 乐观判据，忽略真实取样率，允许理想正确的未来路径。
    if log_e>=0: return True
    mass=sum(log1p(hazard(i,deadline)) for i in queued)
    n=min(room,max(0,deadline-t-lag+1))
    # 报告越晚贡献上限越大。没有剩余时间的样本不能计入。
    for age in range(lag,lag+n):
        mass+=log1p(hazard(0,age))
        if mass+log_e>=-1e-10: return True
    return mass+log_e>=-1e-10
