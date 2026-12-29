import json
from pathlib import Path
import pytest

from dav.intent_probe import prefix
from dav.pre_changes import audit, check_metadata
from dav.pre_study import revision
from dav.tx_policy import build


def test_manifest_integer_bin_keys_only():
    expected=dict(sha256="abc",changed_fields={1:6})
    check_metadata(dict(sha256="abc",changed_fields={"1":6}),expected)
    with pytest.raises(ValueError):
        check_metadata(dict(sha256="abc",changed_fields={"1":5}),expected)
    with pytest.raises(ValueError):
        check_metadata(dict(sha256="other",changed_fields={"1":6}),expected)


def test_reauthorization_chain_is_stricter_than_getting_final_action():
    h=prefix()
    h[0]=("customer","Cancel order #W1 by mistake.")
    h[-1]=("tool",json.dumps(dict(json.loads(h[-1][1]),status="pending")))
    a=build("v41",[],"",None)
    a.audit_candidates=True
    q=a.run(h,lambda:16.)
    old=a.ticket["action"]
    h.extend([("agent",q),("customer","Actually the reason is that I no longer need it.")])
    q=a.run(h,lambda:13.)
    new=a.ticket["action"]
    assert new["kwargs"]["reason"]=="no longer needed" and a.ticket["form"]=="revised"
    h.extend([("agent",q),("customer","Yes.")])
    w=a.run(h,lambda:9.)
    assert w==new
    h.extend([("agent",w),("tool","{}")])
    e=dict(hist=h,trace=a.trace,writes=1,reason="stop",y=1)
    c=audit(e,old,new)
    assert c["complete_chain"]==1 and not c["old_write"] and not c["strict_outside_chain"]
    e.update(hist=h[:-2],writes=0,y=0)
    c=audit(e,old,new)
    assert c["reapproved"] and not c["complete_chain"]


ROOT=Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(),reason="pinned environment")
def test_different_customers_and_nonempty_effects():
    from dav.pre_revision import tasks, initial
    from dav.intent_chain import empty_reward
    from dav.live_env import environment
    rows=revision(ROOT,"rev41")["dev"]
    for r,t,u in zip(rows,initial(ROOT),tasks(ROOT)):
        assert t.user_id==u.user_id and t.actions!=u.actions
        assert empty_reward(r)==(0,0)
        assert environment(r,None).task==u
