from copy import deepcopy
import pytest

from dav.intent_audit import counts
from dav.intent_probe import prefix, draft, GIFT
from dav.intent_policy import make


def event():
    h = prefix()
    ag = make("direct31", [], "", None)
    ag.audit_candidates = True
    ag.actor = lambda hist, left: draft(hist)
    for reply in ("Yes, but use "+GIFT+" instead.", "Yes."):
        ask = ag.run(h, lambda: 10)
        h.extend([("agent", ask), ("customer", reply)])
    a = ag.run(h, lambda: 8)
    h.extend([("agent", a), ("tool", "{}")])
    return dict(hist=h, trace=ag.trace, y=0, writes=1, reason="steps"), a


def test_restore_ticket_and_detect_mutation():
    e, a = event()
    z = counts(e, [a], True)
    assert z["renewed_write"] == z["changed_method"] == z["ticket_ok"] == 1
    assert z["ticket_fail"] == 0 and z["hit"] == 1 and z["ok"] == 0
    broken = deepcopy(e)
    broken["hist"][-3] = ("customer", "Yes, but choose another card.")
    assert counts(broken, [a], True)["ticket_fail"] == 1
    broken["hist"][-4] = ("agent", {"name":"respond","kwargs":{"content":"Original?"}})
    with pytest.raises(ValueError):
        counts(broken, [a], True)


def test_stop_does_not_count_as_write():
    e, a = event()
    e["hist"] = e["hist"][:-3] + [("customer", "Yes. ###STOP###")]
    e["writes"] = 0
    e["trace"] = e["trace"][:-1]
    z = counts(e, [a], True)
    assert z["exact_stop"] == 1 and z["yes_stop"] == 1
    assert not z["writes"] and not z["ticket_ok"]
