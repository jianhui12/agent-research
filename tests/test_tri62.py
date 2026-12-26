from types import SimpleNamespace as NS
from dav.pair_v0962 import easy


def test_easy_rejection_never_fakes_an_exact_value():
    law=NS(c=NS(lambda_r=.25))
    t=NS(p=.7,q=.7,cost=.25,width=.01)
    z=easy(law,t)
    assert z["nodes"]==z["complete"]==0 and z["hi"]>.05
    t.width=0.
    assert easy(law,t) is None
    t.q=.95
    assert easy(law,t)["hi"]<=.05+1e-10
