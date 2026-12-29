from copy import deepcopy

import pytest

from dav.intent_probe import GIFT, draft, prefix
from dav.intent_scope import ticket
from dav.op_policy import action, say
from dav.open_audit import compare, detail, open_stats
from dav.tx_policy import key


def space(i, choices):
    return dict(kind="space", index=i, choices=choices, missing=None, prior=None)


def episode(read=False, twice=False):
    h = prefix()
    i = len(h)
    events = [space(i, [draft(h)]), dict(kind="open_ask", index=i, field="payment")]
    h += [("agent", say("How should we refund you?")), ("customer", GIFT)]
    if twice:
        events += [space(i+2, []), dict(kind="rebuild", index=i+2, asked=i),
                   dict(kind="open_ask", index=i+2, field="item")]
        h += [("agent", say("Which item?")), ("customer", "The shirt.")]
        i += 2
    if read:
        h += [("agent", action("get_product_details", product_id="501")),
              ("tool", '{"product_id":"501","variants":{}}')]
    j = len(h)
    a = draft(h)
    t = ticket(h, a)
    events += [space(j, [a]), dict(kind="rebuild", index=j, asked=i),
               dict(kind="candidate", index=j, action=a, source="plan"),
               dict(kind="disclose", index=j, version=t["scope"]), dict(kind="redeem", index=j+2)]
    h += [("agent", t["ask"]), ("customer", "Yes."), ("agent", a), ("tool", "ok")]
    return dict(hist=h, trace=events, writes=1, y=1, reason="stop", review=1,
                calls=[dict(role="propose", seconds=1.5)]), a


def test_rebuild_with_read_and_new_approval():
    e, ref = episode(read=True)
    d = detail(e, [ref], True)
    assert d["all"]["ticket_ok"] == d["chain"]["strict"] == d["loss"]["success"] == 1
    assert d["cost"]["extra_s"] == 1.5
    c = d["opened"]
    assert c["via_read"] == c["added_exact"] == c["removed_wrong"] == 1
    assert c["exact_disclosed"] == c["added_approved"] == c["added_accepted"] == c["exact_strict"] == 1
    assert c["immediate_write"] == c["empty_to_nonempty"] == 0
    e["hist"][-3] = ("customer", "Yes. ###STOP###")
    d = detail(e, [ref], True)
    assert d["all"]["ticket_fail"] == 1
    assert not d["opened"]["exact_accepted"]


def test_two_questions_one_customer():
    e, ref = episode(twice=True)
    c = open_stats(e, key(ref), 1)
    assert c["sent"] == c["rebuild"] == c["later_exact_accept"] == 2
    assert c["sent_tasks"] == c["rebuild_tasks"] == c["later_exact_accept_tasks"] == 1
    assert c["empty_to_nonempty"] == c["added_strict"] == c["exact_disclosed"] == 1


def test_stop_timeout_and_write_after_answer():
    e, ref = episode()
    i = len(prefix())
    e.update(hist=e["hist"][:i+1]+[("customer", "Yes. ###STOP###")],
             writes=0, y=0, trace=e["trace"][:2])
    c = open_stats(e, key(ref), 0)
    assert c["stop"] == c["answered"] == 1 and not c["usable"]
    e.update(hist=prefix(), reason="timeout")
    c = open_stats(e, key(ref), 0)
    assert c["undispatched"] == 1 and not c["sent"]
    e["hist"] += [("agent", say("Which method?")), ("customer", GIFT), ("agent", ref), ("tool", "ok")]
    e["writes"] = 1
    d = detail(e, [ref], True)
    assert d["opened"]["immediate_write"] == d["all"]["ticket_fail"] == 1
    assert not d["opened"]["later_exact_accept"]


def test_no_skipped_customer_exchange_or_duplicate_draft():
    e, ref = episode(twice=True)
    e["trace"][6]["asked"] = len(prefix())
    with pytest.raises(ValueError):
        open_stats(e, key(ref), 1)
    e, ref = episode(read=True)
    e["hist"][len(prefix())+2] = ("agent", say("Another question?"))
    with pytest.raises(ValueError):
        open_stats(e, key(ref), 1)
    e, ref = episode()
    e["trace"][2]["choices"].append(ref)
    with pytest.raises(ValueError):
        open_stats(e, key(ref), 1)


def test_first_divergence_and_unknown_pool():
    e, ref = episode(twice=True)
    d = detail(e, [ref], True)
    other = deepcopy(e)
    i = len(prefix())+2
    other["hist"][i] = ("agent", say("I will check."))
    other.update(y=0, writes=0, hist=other["hist"][:i+1], trace=other["trace"][:4])
    b = detail(other, [ref], True)
    c = compare(e, other, d, b)
    assert c["strict_win"] == c["cover_win"] == c["same_pool"] == c["ask_strict_win"] == 1
    other["trace"] = []
    c = compare(e, other, d, b)
    assert c["same_history"] and not c["same_pool"]
    other["hist"][0] = ("customer", "Different")
    assert not compare(e, other, d, b)["same_history"]
