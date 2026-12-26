from types import SimpleNamespace
import numpy as np
from dav.pair_v0938 import portfolios,backup


def test_reserve_full_cost_exclude_overlap_and_wide():
    cover=[set(),{1,2,3},{1,2},{2},{3},{4}]
    groups,M=portfolios(cover,[0,3,2,1,1,2],3)
    assert groups[6:]==[(2,4),(3,4),(3,5),(4,5)]
    assert all(list(np.flatnonzero(M[i]))==list(g) for i,g in enumerate(groups))


def test_conditional_max_and_empty_tests():
    groups,M=portfolios([set(),{1},{2}],[0,1,1],2)
    side=np.array([[[0.,3.,2.],[0.,-1.,-1.]]])
    m=SimpleNamespace(d=side.sum(1)[0],side=side,fee=np.array([.25]))
    d,v=backup(m,M)
    assert d.tolist()==[0,2,1,3] and v.tolist()==[4.75]
    m.side=side[:0]
    m.fee=m.fee[:0]
    assert backup(m,M)[1].size==0
