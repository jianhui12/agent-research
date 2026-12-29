"""首次请求的完整覆盖、真实元数据核验和消费限制。"""
from copy import deepcopy
import json
import pytest

from dav.choice_evidence import recover
from dav.choice_refund import ground_refund
from dav.intent_probe import CARD, prefix
from dav.intent_scope import ticket, valid
from dav.open_space import CANCEL, RETURN, build_space
from dav.op_policy import action, say


START = "Hi there! I'm Jane Doe, my email is test@example.invalid, and my ZIP code is 12345. "
REQUEST = "I'd like to return the Coffee Maker and Pet Bed from order #W1"
ORIGINAL = "I'd appreciate it if they could be refunded to the original payment method."
PENDING = ("Hi there! I'm Jane Doe and my postal code is 12345. "
           "I have an order #W1 that I'd like to cancel in full. ")
END = " Could you please assist me with that? My email address is test@example.invalid."
EMPTY = dict(oid=None, operation=None, read=None, choices=[], missing="other", blocked=True)


def history(text, pending=False):
    h = prefix()
    h[0] = "customer", text
    profile = json.loads(h[4][1])
    profile.update(email="test@example.invalid", address={"zip":"12345"},
                   name={"first_name":"Jane","last_name":"Doe"})
    h[4] = "tool", json.dumps(profile)
    order = json.loads(h[6][1])
    order["status"] = "pending" if pending else "delivered"
    for item, label in zip(order["items"], ("Coffee Maker", "Pet Bed")):
        item["name"] = label
    h[6] = "tool", json.dumps(order)
    return h


def test_previously_blocked_pronoun_and_authenticated_profile():
    h = history(START+REQUEST+". "+ORIGINAL)
    copy = deepcopy(h)
    z = ground_refund(h, None, "#W1", build_space(h, resolved="#W1"))
    assert not z["choices"]
    a, = recover(h, None, "#W1", z)["choices"]
    assert h == copy
    assert a == action(RETURN, order_id="#W1", item_ids=["101", "102"], payment_method_id=CARD)
    t = ticket(h, a, "brief")
    assert t and not valid(h, t)
    h += [("agent", t["ask"]), ("customer", "Yes.")]
    assert valid(h, t)


def test_transaction_spans_metadata_and_multiple_turns():
    h = history(START+REQUEST+" for a refund to the original payment method. Thanks!")
    a, = recover(h, None, "#W1", EMPTY)["choices"]
    h = history(REQUEST+".")
    h += [("agent", say("Where should the refund go?")),
          ("customer", START+ORIGINAL+" Thank you for your help.")]
    assert recover(h, None, "#W1", EMPTY)["choices"] == [a]
    assert recover(h, a, "#W1", EMPTY) is EMPTY
    assert recover(h, None, "#W2", EMPTY) is EMPTY


@pytest.mark.parametrize("why,reason", [
    ("I no longer need the items from that order.", "no longer needed"),
    ("The order was placed by mistake.", "ordered by mistake"),
])
def test_qualified_whole_order_and_reason(why, reason):
    h = history(PENDING+why+END, True)
    a, = recover(h, None, "#W1", EMPTY)["choices"]
    assert a == action(CANCEL, order_id="#W1", reason=reason)
    assert ticket(h, a)


@pytest.mark.parametrize("s", [
    START.replace("Jane", "Janet")+REQUEST+". "+ORIGINAL,
    START.replace("12345", "54321")+REQUEST+". "+ORIGINAL,
    START.replace("test@", "wrong@")+REQUEST+". "+ORIGINAL,
    START+REQUEST+". "+ORIGINAL+" Only if there is no fee.",
    START+REQUEST+". "+ORIGINAL+" Stop.",
    START+REQUEST+". "+ORIGINAL+" I will not proceed.",
    START+REQUEST+". "+ORIGINAL+" Transfer the refund to my gift card.",
    START+REQUEST+". "+ORIGINAL+" Return the Pet Bed.",
    START+REQUEST+". "+ORIGINAL+" ###STOP###",
    REQUEST+". "+ORIGINAL.replace("original payment method", "other card"),
    REQUEST+". "+ORIGINAL.replace("refunded", "refunded only if credited"),
    REQUEST+". Also order #W2. "+ORIGINAL,
    REQUEST.replace("Pet Bed", "Luggage")+". "+ORIGINAL,
    REQUEST.replace("Pet Bed", "Coffee Maker")+". "+ORIGINAL,
    REQUEST+". Thanks!",
])
def test_reject_uncovered_clauses_and_conflicts(s):
    assert recover(history(s), None, "#W1", EMPTY) is EMPTY


@pytest.mark.parametrize("text", [
    PENDING.replace("cancel in full", "cancel part of it")+"I no longer need the items.",
    PENDING+"It was ordered by mistake. I no longer need it.",
    PENDING+"No. I placed the order by mistake.",
    PENDING+"I no longer need to cancel it.",
    PENDING+"I no longer need it if the discount is gone.",
])
def test_no_scope_expansion(text):
    assert recover(history(text, True), None, "#W1", EMPTY) is EMPTY


def test_wrong_order_owner_and_existing_results_unchanged():
    h = history(START+REQUEST+". "+ORIGINAL)
    z = recover(h, None, "#W1", EMPTY)
    assert z["choices"] and recover(h, None, "#W1", z) is z
    order = json.loads(h[-1][1])
    order["user_id"] = "other_customer"
    h[-1] = "tool", json.dumps(order)
    assert recover(h, None, "#W1", EMPTY) is EMPTY
