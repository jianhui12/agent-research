"""封闭账户夹具，不读取任务或评分端答案。"""
from copy import deepcopy
import json
import pytest

from dav.intent_probe import CARD, GIFT, prefix
from dav.intent_scope import ticket, valid
from dav.link_bundle import bundle
from dav.open_space import CHANGE, EXCHANGE
from dav.op_policy import action, say
from dav.pre_joint import improve


def basket(request, status="pending", loaded=2, tie=False, overlap=False):
    h = prefix()
    h[0] = "customer", request
    order = json.loads(h[-1][1])
    order["status"] = status
    catalogs = []
    for i, x in enumerate(order["items"]):
        x.update(name=("Travel Lamp", "Desk Fan")[i], options={"color":"white", "size":"small"})
        special = ("amber", "green")[i]
        variants = {}
        for j, (color, size, extra, live) in enumerate([
                ("white", "small", 0, True), ("blue", "small", 2, True),
                (special, "small", 2 if tie else 4, True),
                ("blue", "large", 6, True), ("pink", "small", 1, False),
                (("green", "amber")[i] if overlap else "pink", "large", 1, False)]):
            sku = str(int(x["item_id"])+100*j)
            variants[sku] = dict(price=x["price"]+extra, available=live,
                                 options={"color":color, "size":size})
        catalogs.append(dict(product_id=x["product_id"], variants=variants))
    h[-1] = "tool", json.dumps(order)
    for row in catalogs[:loaded]:
        h.extend([("agent", action("get_product_details", product_id=row["product_id"])),
                  ("tool", json.dumps(row))])
    return h


def ask(h, reply, prompt="What changes do you need?"):
    return h+[("agent", say(prompt)), ("customer", reply)]


def plan(h, prior=None):
    raw = bundle(h, prior, "#W1")
    return improve(h, prior, "#W1", raw)


@pytest.mark.parametrize("verb,status,op", [("Modify", "pending", CHANGE),
                                          ("Exchange", "delivered", EXCHANGE)])
def test_fronted_goals_and_reads(verb, status, op):
    for n in range(3):
        h = ask(basket(verb+" two items.", status, n), "Amber for the lamp and blue for the fan.")
        original = deepcopy(h)
        result = plan(h)
        assert original == h
        if n < 2:
            assert result["read"] == action("get_product_details", product_id=str(501+n))
            assert not result["choices"]
        else:
            a, = result["choices"]
            assert a == action(op, order_id="#W1", item_ids=["101","102"],
                               new_item_ids=["301","202"], payment_method_id=CARD)
            t = ticket(h, a)
            assert t and not valid(h, t)


def test_shared_predicate_revised_and_reauthorized():
    h = basket("Modify the lamp and fan. Both to blue.")
    a, = plan(h)["choices"]
    assert a["kwargs"]["new_item_ids"] == ["201","202"]
    u = ticket(h, a, "brief")
    h += [("agent", u["ask"]), ("customer", "Actually make the second green. Use "+GIFT+".")]
    assert not valid(h, u)
    b, = plan(h, a)["choices"]
    assert b["kwargs"] == dict(a["kwargs"], new_item_ids=["201","302"], payment_method_id=GIFT)
    v = ticket(h, b, "brief")
    assert u["scope"]["amount"] != v["scope"]["amount"]
    h += [("agent", v["ask"]), ("customer", "Yes.")]
    assert valid(h, v) and not valid(h, u)


def test_semantic_matching_is_independent_of_stock_and_price():
    phrase = "One in green and the other in amber."
    h = ask(basket("Modify the lamp and fan."), phrase)
    a, = plan(h)["choices"]
    assert a["kwargs"]["new_item_ids"] == ["301","302"]
    h = ask(basket("Modify the lamp and fan.", overlap=True), phrase)
    s = plan(h)
    assert s["missing"] == "item" and not s["choices"]
    assert "Travel Lamp" in s["prompt"] and "Desk Fan" in s["prompt"]


def test_net_minimum_only_with_free_fields():
    msg = "Modify the lamp to any color and fan to any color."
    h = basket(msg)
    a, = plan(h)["choices"]
    assert a["kwargs"]["new_item_ids"] == ["201","202"]
    # 不能以任意 SKU 编号决定同价偏好，也不能省略未声明自由选择的第二件。
    tied = plan(basket(msg, tie=True))
    assert tied["missing"] == "variant" and len(tied["choices"]) == 4
    assert tied["focus"] == ("Travel Lamp", ["color"])
    assert "pink" not in tied["prompt"]
    assert not plan(basket("Modify the lamp to any color and fan."))["choices"]


def test_grounded_question_and_answer():
    h = basket("Exchange the lamp and fan to green.", "delivered")
    s = plan(h)
    assert s["focus"][0] == "Travel Lamp" and s["prompt"].startswith("For the Travel Lamp,")
    assert "pink" not in s["prompt"] and "yes" not in s["prompt"]
    h = ask(h, "Blue, keep the same size.", s["prompt"])
    a, = plan(h)["choices"]
    assert a["kwargs"]["new_item_ids"] == ["201","302"]


@pytest.mark.parametrize("reply", [
    "Only if below $5.", "I want to return the fan too.", "Use #W123 instead.",
    "Actually stop.", "Yes. ###STOP###", "No thanks.", "Change my address too.",
])
def test_preflight_cannot_be_bypassed(reply):
    h = basket("Modify the lamp and fan, both to blue.")
    stale = bundle(h, None, "#W1")
    h = ask(h, reply)
    assert not plan(h)["choices"]
    assert not improve(h, None, "#W1", stale)["choices"]


def test_pass_through_complete_and_unrelated():
    h = basket("Modify the lamp to blue.")
    ready = bundle(h, None, "#W1")
    assert ready["choices"] and improve(h, None, "#W1", ready) is ready
    other = dict(ready, operation="return_delivered_order_items", missing="item")
    assert improve(h, None, "#W1", other) is other
