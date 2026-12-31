from dav.crest_post import Trace
from dav.crest_run import run
import pytest


@pytest.mark.parametrize("cap",[0,8,24])
def test_lookback(cap):
    trace=Trace(cap,3)
    ids=[(i,None,i>=22) for i in range(-10,30)]
    original=ids.copy()
    trace.trigger(ids,lambda i,x:(x,0,1))
    assert trace.stats[0]==([1,8,8] if cap else [0,0,0])
    assert ids==original
    trace.trigger([],None)
    assert trace.stats[0][0]==int(cap>0)


def test_independent():
    t=Trace(24,10)
    args=("return",713430,8192,482,"surge",5)
    assert run(args)==run(args,diagnostic=t)
