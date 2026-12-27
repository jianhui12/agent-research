from dav.pair_v0973 import available


def test_both_constraints_and_negative_fees():
    d=[(0,0),(.06,.2),(.01,2),(.04,.9),(-.01,-.5)]
    assert available([0,7,9,3,2],d,[.05,1])==(3.,3)
    assert available([0,7,9,3,2],d,[0,0])==(2.,4)
    assert available([0,7,9,3,-1],d,[0,0])==(0.,0)
