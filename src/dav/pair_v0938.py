"""Compare direct, disjoint local, and observation-contingent recovery."""
from itertools import combinations
import numpy as np
from .pair_moments import Law, Rolling, single
from .pair_v0930 import scopes
from .recovery_risk import _operation_template
from .stability31 import common


def portfolios(cover, price, budget, max_size=2):
    # STOP and original singletons include affordable *attempts*, even if
    # completion is impossible. Multi-source sets reserve full commit costs.
    k=len(cover)
    groups=[()]+[(i,) for i in range(1,k)]
    local=[i for i in range(1,k) if len(cover[i])<=max_size]
    for size in range(2,len(local)+1):
        for group in combinations(local,size):
            if sum(price[i] for i in group)>budget:
                continue
            if all(cover[i].isdisjoint(cover[j]) for i,j in combinations(group,2)):
                groups.append(group)
    mask=np.zeros((len(groups),k))
    for i,g in enumerate(groups):
        mask[i,list(g)]=1
    return groups,mask


class PortfolioLaw(Law):
    max_size=2

    def __init__(self,s,c,vs,sources):
        regions=scopes(s,sources)
        self.cover=[set()]+[regions[u] for u in sources]
        self.price=[0]
        self.wide=[0.]
        self.pc=[0.]
        self.spends=[0.]
        def capture(state,u,limit):
            t=_operation_template(state,u,limit)
            full=(state.budgets.recovery_remaining-t.candidate.budgets.recovery_remaining
                  if t.candidate is not None else state.budgets.recovery_remaining+1)
            self.price.append(full)
            self.pc.append(t.p_commit)
            self.spends.append(t.spent)
            w=t.spent-t.p_commit*full
            if w< -1e-9:
                raise ArithmeticError("rollback price")
            self.wide.append(max(0.,w) if len(regions[u])>=3 else 0.)
            return t
        super().__init__(s,c,vs,sources,template=capture,keep_success=True)
        self.groups,self.mask=portfolios(self.cover,self.price,
                            s.budgets.recovery_remaining,self.max_size)


def backup(m,mask):
    d=mask@m.d
    side=m.side@mask.T
    return d,side.max(2).sum(1)-m.fee


class Portfolio(Rolling):
    law_class=PortfolioLaw

    def __init__(self,c,limit):
        super().__init__(c,limit,self.policy)

    def scores(self,m):
        return backup(m,m.law.mask)

    def first(self,m,g):
        return max(g,key=lambda i:round(float(m.d[i]),11))

    def policy(self,m):
        law=m.law
        d,v=self.scores(m)
        q=np.r_[d,v]
        j=int(np.argmax(q.round(11)))
        if j<len(d):
            g=law.groups[j]
            i=self.first(m,g) if g else 0
            result=float(q[j]),"recover" if i else "stop",law.sources[i]
        else:
            g=()
            i=0
            result=float(q[j]),"verify",m.vs[j-len(d)]
        m.meta.update(multi=int(len(g)>1),choices=len(d)-len(m.d),
                      upstream=int(len(law.cover[i])>=3),exposure=float(law.wide[i]),
                      local=int(i>0 and len(law.cover[i])<3))
        return result


def make(u,c,limit):
    return Rolling(c,limit,single) if u=="single" else Portfolio(c,limit)


def audit(rec):
    common(rec["arms"])


EXTRA=("multi","choices","upstream","local","exposure")
ARMS={"fast":None,"single":single,"v38":Portfolio}
