import numpy as np
from dav.pair_v0944 import safe_credit


def test_require_a_common_member_in_all_winning_cells():
    a=np.array([[[0.,4,3],[0,1,0]],[[0.,4,3],[0,1,2]]])
    f=np.array([.25,.25])
    assert safe_credit(a,[1],np.array([True,True]),f)==4.75
    assert safe_credit(a,[1],np.array([False,True]),f)==0.
