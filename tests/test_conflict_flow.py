from copy import deepcopy
import pytest
from dav.conflict_policy import make
from dav.intent_probe import prefix,draft,GIFT
from dav.tx_policy import key
from dav.conflict_flow import verify


def test_recompute_choice_and_changed_fields():
    ag=make("rules34",[], "", None)
    ag.audit_candidates=True
    ag.actor=lambda h,left:draft(h)
    h=prefix()
    h[0]=("customer","Return the shirt on #W1.")
    for reply in ("original card","Yes, but use "+GIFT+" instead.","Yes."):
        q=ag.run(h,lambda:10)
        h += [("agent",q),("customer",reply)]
    a=ag.run(h,lambda:10)
    h += [("agent",a),("tool","ok")]
    e=dict(trace=ag.trace,hist=h,y=1,writes=1,reason="stop")
    r,s=verify(e,key(a))
    assert r["choice_rebuilt"]==r["fixed_and_won"]==r["fresh_accepted"]==1
    assert s["option_fresh_only"]==2 and not s["old_accepted"]
    bad=deepcopy(e)
    next(x for x in bad["trace"] if x["kind"]=="redisclose")["changed"]=[]
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        verify(bad,key(a))
