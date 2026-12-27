"""Optimize the forecast pair, including a STOP choice for each label."""
import numpy as np
from .pair_v0974 import separate
from .pair_v0975 import Allocate,audit,EXTRA,suffix_stats


def paired(q,g,r,b):
    required=np.maximum(r,0.)*q[:,None,None]
    ok=np.all(required[0,:,None,:]+required[1,None,:,:]<=b+1e-12,axis=-1)
    score=g[0,:,None]+g[1,None,:]
    assert ok[0,0]
    ids=np.array(np.unravel_index(np.argmax(np.where(ok,score,-np.inf).round(11)),ok.shape))
    assert score[tuple(ids)]>=separate(q,g,r,b)[0]-1e-8 or np.min(b)<0.
    return ids


class PairAllocation(Allocate):
    assignment=staticmethod(paired)


def make(u,c,limit):
    return PairAllocation(c,limit)


ARMS={"fast":None,"v76":PairAllocation}
