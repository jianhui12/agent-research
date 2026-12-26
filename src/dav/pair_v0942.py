"""Exact screen for insufficient all-commit transaction budgets."""
from .joint_actions import recovery_source_cost
from .pair_v0930 import scopes
from .pair_v0938 import PortfolioLaw, audit, EXTRA
from .pair_v0939 import Direct


def possible(fees,balance):
    if not all(0<=x<2**30 and float(x).is_integer() for x in [balance,*fees]):
        return True
    return sum(map(int,fees))<=balance


class ScreenLaw(PortfolioLaw):
    def __init__(self,s,c,vs,sources):
        cover=scopes(s,sources)
        kept=[]
        for u in sources:
            fees=[recovery_source_cost(s,u)]
            fees.extend(s.graph.versions[v].recompute_cost for v in cover[u] if v!=u)
            if possible(fees,s.budgets.recovery_remaining):
                kept.append(u)
        self.skipped=len(sources)-len(kept)
        super().__init__(s,c,vs,kept)


class Screened(Direct):
    law_class=ScreenLaw

    def scores(self,m):
        m.meta["pruned"]=m.law.skipped if self.previous is None else 0
        return super().scores(m)


def make(u,c,limit):
    return Screened(c,limit)


ARMS={"fast":None,"v42":Screened}
EXTRA=EXTRA+("pruned",)
