import numpy as np
from dav.pair_v0960 import Queue


def test_stale_priority_when_mass_is_merged():
    q=Queue.__new__(Queue)
    q.heap,q.jobs,q.generation,q.seq=[],{},{},0
    q.guard,q.good,q.done,q.nodes=0,np.ones(1),0.,0
    q.rules=[{1:[(0,1.)],2:[(0,1.)]}]
    q.add(0,1,.3)
    q.add(0,2,.4)
    q.add(0,1,.3)
    q.advance()
    assert q.done==.6
    q.advance()
    assert not q.jobs and q.done==1.
