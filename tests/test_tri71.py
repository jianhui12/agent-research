from dav.pair_v0971 import JointBudget
from dav.pair_v0970 import fits


def test_rare_severe_and_common_mild_are_different():
    assert fits((0,0),(.04,.04*60),JointBudget.caps)==(True,False)
    assert fits((0,0),(.06,.06*5),JointBudget.caps)==(False,True)
    assert fits((.04,.8),(.01,.2),JointBudget.caps)==(True,True)
