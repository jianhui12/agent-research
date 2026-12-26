"""Priority scheduling with stale entries and additive re-openings."""
from heapq import heappop,heappush
from .pair_v0959 import LIMIT
from .coupled_terminal import Frontier, Endgame, audit, EXTRA


class Queue(Frontier):
    def __init__(self,*args):
        self.heap=[]
        self.generation={}
        self.seq=0
        super().__init__(*args)

    def rank(self,key):
        return self.jobs[key]

    def add(self,i,mask,w):
        super().add(i,mask,w)
        if mask>self.guard:
            key=i,mask
            self.seq+=1
            self.generation[key]=self.seq
            heappush(self.heap,(-self.rank(key),self.seq,key))

    def advance(self):
        while self.heap:
            _,seq,key=heappop(self.heap)
            if self.generation.get(key)==seq:
                del self.generation[key]
                self.step(key)
                return
        raise ArithmeticError("missing frontier")


def search(engine,law,t):
    f=engine(law,t.b,t.a)
    while f.jobs and f.nodes<LIMIT:
        f.advance()
    lo,hi=f.limits(t.p,t.q)
    return dict(lo=lo,hi=hi,nodes=f.nodes,complete=int(not f.jobs))


class Best(Endgame):
    solver=staticmethod(lambda law,t:search(Queue,law,t))


def make(u,c,limit):
    return Best(c,limit)


ARMS={"fast":None,"v60":Best}
