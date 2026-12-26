"""Single independent choice between continuations at first disagreement."""
import random
from .pair_v0953 import Symmetric
from .pair_v0955 import Bank, unpack, audit, EXTRA


def chance(u,delta):
    return 1. if u<=delta else delta/u


class Lottery(Bank):
    delta=.05

    def __init__(self,c,limit):
        super().__init__(c,limit)
        self.mode=None

    def bind_planner_seed(self,seed):
        self.seed=int(seed)

    def policy(self,m):
        if self.mode is True:
            return super().policy(m)
        raw=unpack(m)
        anchor=Symmetric.policy(self,raw)
        if self.mode is False:
            m.meta.update(raw.meta)
            return anchor
        before=self.left
        proposal=super().policy(m)
        if anchor[1:]==proposal[1:]:
            return proposal
        u=m.meta["terminal_cap"]
        alpha=chance(u,self.delta)
        self.mode=random.Random(self.seed).random()<alpha
        if not self.mode:
            self.left=before
            m.meta.clear()
            m.meta.update(raw.meta)
        m.meta.update(coin=1,admit=int(self.mode),alpha=alpha,
                      liability=alpha*u,candidate_cap=u)
        return proposal if self.mode else anchor


def make(u,c,limit):
    return Lottery(c,limit)


ARMS={"fast":None,"v57":Lottery}
EXTRA=EXTRA+("coin","admit","alpha","liability",)
