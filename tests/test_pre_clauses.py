"""商品定位只读、补齐、改口及边界。"""
from copy import deepcopy
import json
import pytest

from dav.intent_probe import CARD, GIFT, prefix
from dav.intent_scope import ticket, valid
from dav.link_bundle import bundle
from dav.op_policy import action, say
from dav.pre_clauses import refine, _clean
from dav.pre_joint import improve


META = "Hello! My name is Jane Doe, my email is test@example.invalid and my ZIP code is 12345. "
NAMES = ("Smart Watch", "Luggage Set")


def setup_history(n=0, verb="change"):
    h = prefix()
    h[0] = "customer", META+"I want to "+verb+" the Smart Watch and Luggage Set."
    order = json.loads(h[-1][1])
    order["status"] = "pending" if verb == "change" else "delivered"
    catalogs = []
    for x, name in zip(order["items"], NAMES):
        x.update(name=name, options={"color":"white"})
        rows = {str(int(x["item_id"])+100*j): dict(available=True, price=x["price"]+j,
                                                  options={"color":color})
                for j, color in enumerate(("white", "blue", "green"))}
        catalogs.append(dict(product_id=x["product_id"], variants=rows))
    h[-1] = "tool", json.dumps(order)
    for cat in catalogs[:n]:
        h += [("agent", action("get_product_details", product_id=cat["product_id"])),
              ("tool", json.dumps(cat))]
    return h


def before(h, prior=None):
    return improve(h, prior, "#W1", bundle(h, prior, "#W1"))


def result(h, prior=None):
    return refine(h, prior, "#W1", before(h, prior))


@pytest.mark.parametrize("verb", ["change", "exchange"])
def test_read_in_order_then_clarify(verb):
    for n in range(3):
        h = setup_history(n, verb)
        saved = deepcopy(h)
        z = result(h)
        assert h == saved and not z["choices"]
        if n < 2:
            assert z["read"] == action("get_product_details", product_id=str(501+n))
        else:
            assert not z["read"] and z["missing"] == "variant"
            assert z["prompt"].startswith("For the Smart Watch,")


def test_two_items_payment_revision_and_fresh_consent():
    h = setup_history(2)
    h += [("agent", say(result(h)["prompt"])),
          ("customer", "For the Smart Watch, I want the version with blue. "
                       "For the Luggage Set, I want the version with green.")]
    a, = result(h)["choices"]
    assert a["kwargs"] == dict(order_id="#W1", item_ids=["101","102"], new_item_ids=["201","302"],
                               payment_method_id=CARD)
    t = ticket(h, a, "brief")
    h += [("agent", t["ask"]), ("customer", "Actually make the second blue. Use "+GIFT+".")]
    assert not valid(h, t)
    b, = result(h, a)["choices"]
    assert b["kwargs"] == dict(a["kwargs"], new_item_ids=["201","202"], payment_method_id=GIFT)
    fresh = ticket(h, b, "brief")
    assert fresh and not valid(h, fresh)
    h += [("agent", fresh["ask"]), ("customer", "Yes.")]
    assert valid(h, fresh) and not valid(h, t)


@pytest.mark.parametrize("reply", ["Stop.", "No thanks.", "If it is cheaper.", "Use #W9.",
                                   "I want to cancel too.", "Yes. ###STOP###", "Not the watch."])
def test_stop_conditions_even_with_stale_input(reply):
    h = setup_history()
    pending = before(h)
    h += [("agent", say("Anything else?")), ("customer", reply)]
    z = refine(h, None, "#W1", pending)
    assert not z["choices"] and not z["read"]


def test_conservative_prefix_and_partial_read():
    assert _clean(META+"Use "+GIFT+".", {}, []) == "use "+GIFT+"."
    text = "my name is hold off. change the color."
    assert _clean(text, {}, []) == text
    assert _clean(META+"Stop.", {"email":"other@example.invalid"}, []) == (META+"Stop.").lower()
    h = setup_history()
    h[0] = "customer", META+"I need to change two items, the Luggage Set and another item."
    z = result(h)
    assert z["read"] == action("get_product_details", product_id="502")
    assert not z["choices"]


def test_unknown_product_and_wrong_account():
    h = setup_history()
    h[0] = "customer", META+"I want to change a desktop computer."
    assert not result(h)["read"] and not result(h)["choices"]
    h = setup_history()
    raw = before(h)
    order = json.loads(h[-1][1])
    order["user_id"] = "other"
    h[-1] = "tool", json.dumps(order)
    z = refine(h, None, "#W1", raw)
    assert not z["read"] and not z["choices"]
