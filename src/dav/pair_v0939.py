"""Ablate only the post-verification portfolio option."""
from .pair_v0938 import Portfolio, audit, EXTRA


class Direct(Portfolio):
    def scores(self,m):
        return m.law.mask@m.d,m.single


def make(u,c,limit):
    return Direct(c,limit)


ARMS={"fast":None,"v39":Direct}
