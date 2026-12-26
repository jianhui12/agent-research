"""Fixed-order, fixed-work terminal certificate."""
from .coupled_terminal import Frontier, Endgame, audit, EXTRA


LIMIT=128


def run(f,limit):
    while f.jobs and f.nodes<limit:
        f.step(next(iter(f.jobs)))


def solve(law,t):
    f=Frontier(law,t.b,t.a)
    run(f,LIMIT)
    lo,hi=f.limits(t.p,t.q)
    return dict(lo=lo,hi=hi,nodes=f.nodes,complete=int(not f.jobs))


class FIFO(Endgame):
    solver=staticmethod(solve)


def make(u,c,limit):
    return FIFO(c,limit)


ARMS={"fast":None,"v59":FIFO}
