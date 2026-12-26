"""Upper mass of realizable shared-success leaves."""
from .pair_v0960 import Queue,search
from .coupled_terminal import Endgame,audit,EXTRA


class Posterior(Queue):
    def rank(self,key):
        return self.weight(key)


class Weighted(Endgame):
    solver=staticmethod(lambda law,t:search(Posterior,law,t))


def make(u,c,limit):
    return Weighted(c,limit)


ARMS={"fast":None,"v61":Weighted}
