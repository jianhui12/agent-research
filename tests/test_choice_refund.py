"""取消和退货长句。每次用原始前缀试签，生成方案不会使客户批准。"""
from copy import deepcopy
import json
import pytest

from dav.choice_refund import ground_refund
from dav.intent_probe import CARD, GIFT, prefix
from dav.intent_scope import ticket, valid
from dav.open_space import CANCEL, RETURN, build_space
from dav.op_policy import action, say


COURTESY = " Let me know if you need any more information."
CANCEL_TEXT = "Please cancel my entire order #W1 because I no longer need the items."
RETURN_TEXT = "I would like to return the Shirt and Pants from order #W1."


def history(text, cancel=False):
    h = prefix()
    h[0] = "customer", text
    if cancel:
        order = json.loads(h[-1][1])
        order["status"] = "pending"
        h[-1] = "tool", json.dumps(order)
    return h


def solve(h, prior=None):
    old = build_space(h, prior, resolved="#W1")
    assert not old["choices"]
    return ground_refund(h, prior, "#W1", old)


def test_order_scope_is_independent_of_reason_and_metadata():
    h = history(CANCEL_TEXT+COURTESY, True)
    saved = deepcopy(h)
    a, = solve(h)["choices"]
    assert saved == h and a == action(CANCEL, order_id="#W1", reason="no longer needed")
    t = ticket(h, a)
    assert t and not valid(h, t)
    h += [("agent", t["ask"]), ("customer", "Yes.")]
    assert valid(h, t)


@pytest.mark.parametrize("polite,where,pm", [
    ("I'd appreciate if the refund could go back to", "my original payment method", CARD),
    ("I'd appreciate it if my refund could be sent to", "my gift card", GIFT),
])
def test_explicit_return_items_and_single_channel(polite, where, pm):
    h = history(f"{RETURN_TEXT} {polite} {where}.")
    a, = solve(h)["choices"]
    assert a == action(RETURN, order_id="#W1", item_ids=["101", "102"], payment_method_id=pm)
    assert ticket(h, a) and not valid(h, ticket(h, a))


def test_no_implicit_refund_or_inferred_item():
    h = history(RETURN_TEXT+COURTESY)
    z = solve(h)
    assert not z["choices"] and z["missing"] == "payment"
    h = history("Please return the Shirt and the Camera. Use the original card."+COURTESY)
    assert not solve(h)["choices"]


@pytest.mark.parametrize("tail", [
    " Not the Pants.", " If I can get a refund by tomorrow.", " Only if there is no fee.",
    " No, stop.", " Wait until tomorrow.", " Use credit_card_9999.", " Yes. ###STOP###",
    " Use my gift card.", " Use order #W2.", " Exchange the Shirt instead.",
    " I no longer want to return them.", " I want to keep my Shirt.",
])
def test_conditional_withdrawal_conflicting_channel_or_order(tail):
    h = history(RETURN_TEXT+" Refund to the original payment method."+COURTESY)
    h += [("agent", say("Anything else?")), ("customer", tail)]
    assert not solve(h)["choices"]


@pytest.mark.parametrize("text", [
    "Please cancel my order, just the Shirt. Ordered by mistake.",
    "Cancel one item from my order. Ordered by mistake.",
    "Cancel my order if it has not shipped. Ordered by mistake.",
    "Cancel my order. I no longer need to cancel it.",
    "Cancel my order. Ordered by mistake. Refund to my gift card.",
    "Cancel my order. I ordered by mistake and it is no longer needed.",
])
def test_whole_order_and_unique_reason_required(text):
    assert not solve(history(text+COURTESY, True))["choices"]


def test_scope_identity_prior_and_stale_space():
    h = history(CANCEL_TEXT+COURTESY, True)
    old = build_space(h, resolved="#W1")
    a, = ground_refund(h, None, "#W1", old)["choices"]
    assert not ground_refund(h, a, "#W1", old)["choices"]
    assert not ground_refund(h, None, "#W9", old)["choices"]
    order = json.loads(h[-1][1])
    order["user_id"] = "different"
    h[-1] = "tool", json.dumps(order)
    assert not ground_refund(h, None, "#W1", old)["choices"]
