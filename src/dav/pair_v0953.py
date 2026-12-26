"""Success bonus net of destroying the original success."""
import numpy as np
from .pair_v0942 import Screened, audit, EXTRA
from .pair_v0952 import GroupLaw


def correction(ok,mask,k):
    change=ok-ok[:,:1]
    return change[:,k:]-change[:,:k]@mask[k:].T


class SymLaw(GroupLaw):
    def __init__(self,*args):
        super().__init__(*args)
        k=self.g.shape[1]
        self.g+=self.bonus*(self.ok[:,:k]-self.ok[:,:1])
        self.adjust=self.bonus*correction(self.ok,self.mask,k)


class Symmetric(Screened):
    law_class=SymLaw

    def scores(self,m):
        d,v=super().scores(m)
        d[len(m.d):]+=m.law.mass@m.law.adjust
        return d,v


def make(u,c,limit):
    return Symmetric(c,limit)


ARMS={"fast":None,"v53":Symmetric}
