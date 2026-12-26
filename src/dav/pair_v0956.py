"""Control whole-policy opportunity loss at the first actual departure."""
from .pair_v0953 import Symmetric
from .pair_v0954 import cap
from .pair_v0955 import Bank, unpack, audit, EXTRA


def first_check(original,proposal,upper,limit):
    if original[1:]==proposal[1:]:
        return "same"
    return "activate" if upper<=limit else "wait"


class First(Bank):
    delta=.05
    def __init__(self,c,limit):
        super().__init__(c,limit)
        self.crossed=False
        self.allow=self.delta

    def policy(self,m):
        if self.crossed:
            return super().policy(m)
        before=self.left
        raw=unpack(m)
        anchor=Symmetric.policy(self,raw)
        proposal=super().policy(m)
        u=m.meta["terminal_cap"]
        decision=first_check(anchor,proposal,u,self.allow)
        if decision=="activate":
            self.crossed=True
            m.meta.update(admit=1,liability=u,threshold=self.allow)
        elif decision=="wait":
            self.left=before
            g,kind,v=anchor
            law=m.law
            z=m.loss+law.bonus*float(law.mass@(law.old>0))-g
            fee=0.
            if kind=="verify":
                fee=self.c.lambda_v*m.s.graph.versions[v].verify_cost
            elif kind=="recover":
                fee=self.c.lambda_r*law.spends[law.sources.index(v)]
            k=m.s.budgets.verification_remaining+m.s.budgets.recovery_remaining+1
            h=cap(z+before,fee,2*law.bonus,k)
            m.meta.update(raw.meta)
            m.meta.update(debit=0.,remaining=before,waited=1,rejected_cap=u,
                          terminal_cap=h,initial_cap=h if not self.log else 0.,
                          cert=int(h<1-1e-9))
            return anchor
        return proposal


def make(u,c,limit):
    return First(c,limit)


ARMS={"fast":None,"v56":First}
EXTRA=EXTRA+("admit","liability","waited","rejected_cap",)
