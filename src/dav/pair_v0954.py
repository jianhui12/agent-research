"""Supermartingale bound on the deployed rolling rule, not just the last action."""
import numpy as np
from .pair_v0953 import SymLaw, Symmetric, audit, EXTRA


def cap(potential,fee,minimum,steps):
    if potential+1e-8<fee:
        raise ArithmeticError("infeasible residual bound")
    return min(1.,max(0.,float(potential-fee+steps*1e-8)/minimum))


class AccountLaw(SymLaw):
    def __init__(self,*args):
        super().__init__(*args)
        self.g-=self.c.lambda_r*np.asarray(self.wide)[None,:]


class Accounted(Symmetric):
    law_class=AccountLaw

    def policy(self,m):
        action=super().policy(m)
        law=m.law
        g,kind,u=action
        z=m.loss+law.bonus*float(law.mass@(law.old>0))-g
        fee=0.
        if kind=="verify":
            fee=self.c.lambda_v*m.s.graph.versions[u].verify_cost
        elif kind=="recover":
            i=law.sources.index(u)
            fee=self.c.lambda_r*(law.spends[i]+law.wide[i])
        k=m.s.budgets.verification_remaining+m.s.budgets.recovery_remaining+1
        bound=cap(z,fee,2*law.bonus,k)
        m.meta.update(terminal_cap=bound,cert=int(bound<1-1e-9),
                      potential=float(z),initial_cap=bound if not self.log else 0.)
        return action


def make(u,c,limit):
    return Accounted(c,limit)


ARMS={"fast":None,"v54":Accounted}
EXTRA=EXTRA+("cert","initial_cap",)
