"""历史账本直接约束误写。新批与旧单固定同一错误定义，任何订单只取证一次。"""
from math import log, expm1, log1p
from .renew_bound import limit
from .tide_cal import lower


class Calibrate:
    def __init__(self, delta=.01):
        self.k=self.n=0
        self.delta=delta
        self.s=0.

    def add(self, y):
        if y not in (0,1):
            raise ValueError("known error required")
        self.n+=1
        self.k+=int(y)
        self.s=max(self.s,lower(self.k,self.n,self.delta))


def price(m,lam,s):
    if not (type(m)==int and m>=1 and lam>0 and 0<s<=1):
        raise ValueError("batch")
    u=m*(-expm1(-lam))/s
    if u>=1:
        raise ValueError("infeasible")
    return -log1p(-u)


def raise_rate(n,k,s,d):
    if not (n>k>=0 and 0<s<=1 and d>0):
        raise ValueError("history")
    return -log1p(s*expm1(-d)/(n-k))


class Ledger:
    def __init__(self, lam=.0105, alpha=.02):
        if not (0<lam<1 and 0<alpha<1):
            raise ValueError("ledger")
        self.lam=lam
        self.bill=-log(alpha)
        self.n=self.closed=self.seen=0
        self.upper=0.
        self.pending=None

    @property
    def cash(self):
        return limit(self.n)-self.upper

    def allowed(self):
        return self.upper+1<=limit(self.n+1)

    def write(self):
        if not self.allowed() or (self.pending and self.pending[0]=="old"):
            raise ValueError("not released")
        self.n+=1
        self.upper+=1

    def chunk(self,s):
        if s<=0:
            return 1
        cap=s/(-expm1(-self.lam))
        return max(1,int(cap*min(.95,max(.35,-expm1(-max(0,self.cash-32)*self.lam)))))

    def batch(self,s):
        if self.pending or self.closed>=self.n:
            raise ValueError("ledger busy")
        m=self.n-self.closed
        self.pending=("batch",m,price(m,self.lam,s),self.lam)
        return self.pending

    def skip(self):
        if self.pending:
            raise ValueError("ledger busy")
        self.bill+=self.lam*(self.n-self.closed)
        self.closed=self.n
        self._update()

    def review(self,s,d=.9):
        if self.pending or self.closed!=self.n:
            raise ValueError("ledger busy")
        eta=raise_rate(self.n,self.seen,s,d)
        self.pending=("old",self.seen,d,eta)
        return self.pending

    def settle(self,receipt,y):
        if receipt is None or self.pending is not receipt or y not in (0,1):
            raise ValueError("mismatched report")
        kind,m,a,r=receipt
        if kind=="old":
            self.lam+=r
            self.bill+=r*m
        else:
            self.closed+=m
        self.bill+=a*y
        self.seen+=1
        self.pending=None
        self._update()

    def _update(self):
        self.upper=min(self.upper,self.bill/self.lam+self.n-self.closed)


def reviews(bank,s,h,max_count,charge=.9):
    """求在每次回报全阴时，首次够预留 h 笔所需的重查数。"""
    if bank.n!=bank.closed or bank.pending or s<=0:
        return 0
    target=limit(bank.n+h)-h
    bill,rate=bank.bill,bank.lam
    for i in range(min(bank.n-bank.seen,max_count)+1):
        if min(bank.upper,bill/rate)<=target:
            return i
        k=bank.seen+i
        if k>=target or k==bank.n:
            break
        r=raise_rate(bank.n,k,s,charge)
        rate+=r
        bill+=r*k
    return None
