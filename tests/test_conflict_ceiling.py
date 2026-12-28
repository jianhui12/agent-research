from dav.conflict_ceiling import visible
from dav.intent_probe import prefix, draft
from dav.op_policy import say


def test_requires_observed_agent_boundary():
    h = prefix()
    a = draft(h)
    assert visible(h,a) == "target_not_read"
    assert visible(h+[("agent",say("next"))],a) == "ready"
    assert visible(h[:2],a) == "not_identified"
    a["kwargs"]["item_ids"] = ["999"]
    assert visible(h+[("agent",say("next"))],a) == "still_blocked"
