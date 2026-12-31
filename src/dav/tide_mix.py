"""在看见候选的报告之前，随机决定是否支付同轮对照费用。"""
from functools import lru_cache
from math import log1p
from .tide_fresh import Ticket,hazard


def distribution(d,pi,u=.90,v=.005):
    if not (0<=d<=1 and 0<pi<=1 and 0<=u<=1 and 0<=v<=1):
        raise ValueError("probability")
    z=max(0.,u+v-1)
    return ((pi*(u-z),d/pi),(pi*z,d/pi-1),(v-pi*z,-1.))


@lru_cache(maxsize=4096)
def design(age,price=.25):
    d=hazard(0,age)
    best=(-1.,1.,0.)
    for pi in (.25,.5,.75,1.):
        atoms=distribution(d,pi)
        a,b=0.,1-1e-8
        for _ in range(36):
            m=(a+b)/2
            if sum(q*x/(1+m*x) for q,x in atoms)>0: a=m
            else: b=m
        gain=sum(q*log1p(a*x) for q,x in atoms)/(1+price*pi)
        best=max(best,(gain,pi,a))
    return best


class Mix(Ticket):
    def add(self,t,stamp,y,c):
        if self.open or not self.start<=stamp<=t<=self.end or stamp<=self.last:
            raise ValueError("time")
        self.last=stamp
        _,pi,b=design(self.end-stamp)
        # c=None 表示预先随机未委托。决定不收费的随机数不进入预测设计。
        w=0. if c is None else c/pi
        self.log_e+=log1p(b*(hazard(stamp,self.end)*w-y))
        self.open=self.log_e>=0.
        return self.open
