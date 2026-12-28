import pytest
from dav.intent_probe import prefix, draft, CARD, GIFT
from dav.op_policy import say, WRITES
from dav.tx_policy import build


def create(name="guard32"):
    a = build(name, [], "", None)
    a.binder = lambda h: None
    a.actor = lambda h, left: draft(h) if len(h) == len(prefix()) else say("Where should the refund go?")
    return a


def answer(a, h, text):
    msg = a.run(h, lambda: 5.)
    assert msg["name"] == "respond"
    return h + [("agent", msg), ("customer", text)]


@pytest.mark.parametrize("name", ["guard32", "v32"])
def test_change_goods_then_payment(name):
    a = create(name)
    h = answer(a, prefix(), "Actually, return the pants instead.")
    h = answer(a, h, "Use "+GIFT+" instead.")
    msg = a.run(h, lambda: 4)
    assert msg["name"] == "respond"
    if name == "v32":
        assert "Shirt" in str(msg) and GIFT in str(msg) and a.ticket
    else:
        assert "Shirt" not in str(msg) and a.ticket is None
        assert a.trace[-1]["kind"] == "stale_patch_refused"
        assert a.run(h+[("agent", msg), ("customer", "Yes.")], lambda: 3)["name"] not in WRITES


def test_revert_is_new_proposal():
    a = create()
    h = answer(a, prefix(), "Use "+GIFT+" instead.")
    h = answer(a, h, "Actually use "+CARD+" instead.")
    h = answer(a, h, "Yes.")
    assert a.exposures() == 3 and a.ticket["index"] == len(h)-2
    assert a.run(h, lambda: 3) == draft(h[:7])


def test_cannot_loop_on_repeated_revision():
    a, h = create(), prefix()
    for pm in [GIFT, CARD]*3:
        h = answer(a, h, "Use "+pm+" instead.")
    assert a.run(h, lambda: 4)["name"] not in WRITES and a.paused and a.exposures() == 6


@pytest.mark.parametrize("withdraw", ["Stop.", "No thanks", "Do not submit that.", "Never mind!", "Yes. ###STOP###"])
def test_scope_withdrawal(withdraw):
    a, h = create(), prefix()
    q = a.run(h, lambda: 10)
    assert a.trace[-1]["kind"] == "scope_ask"
    msg = a.run(h+[("agent", q), ("customer", withdraw)], lambda: 9)
    assert msg["name"] not in WRITES and a.paused and not a.ticket and not a.pending


def test_nonadjacent_confirmation():
    a = create()
    h = answer(a, prefix(), "No, please change this.")
    h += [("agent", say("Something else?")), ("customer", "Yes.")]
    assert a.run(h, lambda: 5)["name"] not in WRITES and not a.ticket and a.paused
