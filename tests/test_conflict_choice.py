from copy import deepcopy
import json

import pytest

from dav.conflict_choice import question, select
from dav.intent_probe import prefix, draft, CARD, GIFT
from dav.intent_scope import ticket, valid
from dav.op_policy import action


def pair(h):
    a = draft(h)
    return [a, dict(a, kwargs=dict(a["kwargs"], payment_method_id=GIFT))]


def test_method_selection_is_not_a_ticket():
    h = prefix()
    proposals = pair(h)
    q = question(h, proposals)
    assert q["field"] == "payment_method_id" and CARD in str(q["ask"]) and GIFT in str(q["ask"])
    assert "approve" not in str(q["ask"]) and "authorize" not in str(q["ask"])
    assert select(q, "Refund it to my original card.") == proposals[0]
    for answer in ("Option 2", "the second one", GIFT, "Please use my gift card."):
        assert select(q, answer) == proposals[1]
    edited = select(q, "2")
    edited["kwargs"]["item_ids"].append("999")
    assert select(q, "2") == proposals[1]
    next_h = h+[("agent", q["ask"]), ("customer", "Option 2")]
    t = ticket(next_h, proposals[1])
    assert t and not valid(next_h, t)
    assert valid(next_h+[("agent", t["ask"]), ("customer","Yes.")], t)


@pytest.mark.parametrize("s", ["Yes.", "yes but 2", "Neither", "I choose 2 if free", "2 ###STOP###",
                               "not 1", "1 or 2", "option 1 and 2", "2?", "2 instead", "Stop!",
                               "2, but exchange it", "No", "option 12", "Both", "1 and "+GIFT])
def test_no_guessing(s):
    h = prefix()
    assert select(question(h, pair(h)), s) is None


def test_recheck_account_and_ambiguous_projection():
    h = prefix()
    a, b = pair(h)
    assert question(h, [a]) is None and question(h, [a,a]) is None
    assert question(h[:1], [a,b]) is None
    unrelated = deepcopy(b)
    unrelated["kwargs"]["order_id"] = "#W9"
    assert question(h, [a,unrelated]) is None
    unknown = deepcopy(b)
    unknown["kwargs"]["payment_method_id"] = "gift_card_999"
    assert question(h, [a, unknown]) is None
    c = deepcopy(a)
    c["kwargs"]["item_ids"] = ["102"]
    q = question(h, [a,c])
    assert q["field"] == "item_ids" and "USD 30.00" in str(q["ask"])
    assert select(q, "Return the pants.") == c and select(q, "101") == a
    assert question(h, [a,b,c]) is None
    h[-1] = ("tool", json.dumps(dict(json.loads(h[-1][1]), user_id="someone_else")))
    assert question(h, [a,b]) is None


def test_same_color_is_not_a_unique_variant():
    h = prefix()
    h[0] = ("customer", "Exchange the shirt on #W1 for blue.")
    variants = {code: dict(options=dict(size=size, color="blue"), price=23., available=True)
                for code, size in [("301","medium"), ("302","large")]}
    h += [("agent",action("get_product_details",product_id="501")),
          ("tool",json.dumps(dict(product_id="501",variants=variants)))]
    actions = [action("exchange_delivered_order_items",order_id="#W1",item_ids=["101"],
                      new_item_ids=[code],payment_method_id=CARD) for code in variants]
    q = question(h, actions)
    assert q["field"] == "new_item_ids" and "USD 23.00" in str(q["ask"])
    assert select(q, "the blue one") is None
    assert select(json.loads(json.dumps(q)), "the large one, please.") == actions[1]
    assert select(q, "301") == actions[0]
