import json
from pathlib import Path
import pytest

from dav.intent_scope import valid
from dav.intent_probe import prefix
from dav.op_policy import WRITES
from dav.pre_verb import imperative, VERBS
from dav.tx_policy import build


@pytest.mark.parametrize("op,reply",[
    ("cancel_pending_order","Yes, please cancel the order."),
    ("modify_pending_order_items","Yes! Please apply these changes."),
    ("return_delivered_order_items","Yes, please submit the return."),
    ("exchange_delivered_order_items","Yes, that's correct. Please submit the exchange.")])
def test_no_scope_lifting(op,reply):
    assert [name for name in VERBS if imperative(reply,name)]==[op]
    for suffix in [" ###STOP###"," But only one item."," And cancel my other order.",
                   " if free", " with card 5678", " Never mind", " No", "?", " except the chair"]:
        assert not imperative(reply+suffix,op)


@pytest.mark.parametrize("reply,allowed",[
    ("Yes, please submit the return.",True),("Yes, please process my return.",True),
    ("Yes, please cancel the order.",False),("Submit the return.",False),
    ("Yes, please submit the return for order #W2.",False),
    ("Yes, please submit the return. ###STOP###",False),("Yes, submit the return if free.",False)])
def test_same_copy_and_stricter_than_action_substring(reply,allowed):
    h=prefix()
    a=build("v43",[],"",None)
    b=build("v42",[],"",None)
    q=a.run(h,lambda:12.)
    assert q==b.run(h,lambda:12.) and a.ticket["scope"]==b.ticket["scope"]
    h.extend([("agent",q),("customer",reply)])
    assert not valid(h,b.ticket)
    assert valid(h,a.ticket)==allowed
    assert not valid(h+[("agent",q),("customer",reply)],a.ticket)
    w=a.run(h,lambda:9.)
    assert (w["name"] in WRITES)==allowed


def test_identity_and_scope_still_bound():
    h=prefix()
    a=build("v43",[],"",None)
    q=a.run(h,lambda:12.)
    o=json.loads(h[-1][1])
    o["status"]="pending"
    h[-1]=("tool",json.dumps(o))
    assert not valid(h+[("agent",q),("customer","Yes, please submit the return.")],a.ticket)


ROOT=Path("results/external_tau_59a200c")


@pytest.mark.skipif(not ROOT.is_dir(),reason="pinned environment")
def test_reserved_accounts_excluded():
    from dav.pre_final import tasks,summary,study
    from dav.live_env import environment
    rows=study(ROOT,"pre43")["dev"]
    assert len(rows)==summary(ROOT)["n"]==16
    for r,t in zip(rows,tasks(ROOT)):
        assert environment(r,None).task==t
