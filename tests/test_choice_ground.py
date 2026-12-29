"""合成可见目录与对话。验证新覆盖、保守拒绝和版本失效。"""
from copy import deepcopy
import json
import pytest

from dav.choice_ground import ground
from dav.choice_space import expand
from dav.intent_probe import CARD, prefix
from dav.intent_scope import ticket, valid
from dav.link_bundle import bundle
from dav.op_policy import action, say
from dav.pre_joint import improve
from dav.pre_clauses import refine


LAMP = ("Desk Lamp", ["color", "power source"],
        [("white", "AC"), ("black", "USB"), ("white", "USB"), ("black", "AC")])
SEAT = ("Office Chair", ["color", "armrests"],
        [("white", "yes"), ("black", "no"), ("black", "yes")])
BUDS = ("Wireless Earbuds", ["color", "battery life", "water resistance"],
        [("blue", "3 hours", "IPX4"), ("black", "4 hours", "IPX7"), ("black", "3 hours", "IPX7")])
CAMERA = ("Digital Camera", ["resolution", "storage type"],
          [("20 MP", "internal"), ("30 MP", "SD card"), ("30 MP", "internal")])


def setup(text, reply, articles=(LAMP, SEAT), loaded=2):
    h = prefix()
    h[0] = "customer", text
    order = json.loads(h[-1][1])
    order["status"] = "delivered" if "exchange" in text.lower() else "pending"
    catalogs = []
    for x, (name, keys, rows) in zip(order["items"], articles):
        x.update(name=name, options=dict(zip(keys, rows[0])))
        variants = {str(int(x["item_id"])+i*100):dict(options=dict(zip(keys, opts)),
                    price=x["price"]+i, available=True) for i, opts in enumerate(rows)}
        catalogs.append(dict(product_id=x["product_id"], variants=variants))
    h[-1] = "tool", json.dumps(order)
    h += [("agent", say("Which specifications do you want?")), ("customer", reply)]
    for cat in catalogs[:loaded]:
        h += [("agent", action("get_product_details", product_id=cat["product_id"])),
              ("tool", json.dumps(cat))]
    return h


def old(h, prior=None):
    b = bundle(h, prior, "#W1")
    s = refine(h, prior, "#W1", improve(h, prior, "#W1", b))
    return expand(h, prior, "#W1", s)


def plan(h, prior=None):
    return ground(h, prior, "#W1", old(h, prior))


def test_independent_courtesy_restores_read_and_partial_offers():
    initial = "I want to change the Desk Lamp, if possible."
    reply = "For the Desk Lamp, I'd like it to be black. Let me know if you need more information."
    h = setup(initial, reply, loaded=0)
    assert old(h)["blocked"]
    assert plan(h)["read"] == action("get_product_details", product_id="501")
    h = setup(initial, reply)
    s = plan(h)
    assert s["missing"] == "variant" and len(s["choices"]) == 2
    assert s["profiles"] == [{"color":"fixed", "power source":"unknown"}]
    assert len(set(s["queries"][0]["groups"])) == 2


def test_scoped_boolean_and_restricted_without():
    initial = "Please modify the Office Chair."
    h = setup(initial, "For the Office Chair, black without armrests.")
    assert old(h)["blocked"]
    z = plan(h)
    assert not z["missing"]
    a, = z["choices"]
    assert a["kwargs"]["new_item_ids"] == ["202"] and ticket(h, a)
    for tail in ("without charging me", "without an extra fee", "without armrests or a fee"):
        z = plan(setup(initial, "For the Office Chair, black "+tail+"."))
        assert not z["choices"] and not z.get("suggestible")


def test_cross_item_units_and_storage_do_not_select_a_payment_card():
    h = setup("Please exchange two items.",
              "Wireless Earbuds: Black, 4-hour battery life, IPX7 water resistance. "
              "Digital Camera: 30MP, SD card storage.", (BUDS, CAMERA))
    saved = deepcopy(h)
    assert not old(h)["choices"]
    s = plan(h)
    assert h == saved and not s["missing"]
    a, = s["choices"]
    assert a["kwargs"] == dict(order_id="#W1", item_ids=["101","102"],
                               new_item_ids=["201","202"], payment_method_id=CARD)
    assert ticket(h, a) and not valid(h, ticket(h, a))


def test_revise_requires_new_approval_on_unedited_history():
    h = setup("Please modify my Desk Lamp, if possible.",
              "For the Desk Lamp, I'd like it to be black, with a USB power source.")
    a, = plan(h)["choices"]
    t = ticket(h, a, "brief")
    assert a["kwargs"]["new_item_ids"] == ["201"] and t
    h += [("agent", t["ask"]), ("customer", "Actually make the Desk Lamp white, with USB power source.")]
    assert not valid(h, t)
    b, = plan(h, a)["choices"]
    u = ticket(h, b, "brief")
    assert b["kwargs"]["new_item_ids"] == ["301"]
    assert u and not valid(h, u) and u["scope"] != t["scope"]
    assert "if possible" in " ".join(s for r,s in h if r == "customer")


@pytest.mark.parametrize("constraint", [
    "Only if it costs less than $50.", "If possible without a surcharge.",
    "Please stop.", "Yes. ###STOP###", "Use order #W9 instead.", "Cancel my order.",
    "Black and white.", "Use credit_card_9999.", "I need a purple lamp.",
])
def test_no_bypass_on_late_constraints(constraint):
    h = setup("Please modify my Desk Lamp, if possible.", "Desk Lamp: black, USB.")
    s = old(h)
    h += [("agent", say("Any conditions?")), ("customer", constraint)]
    z = ground(h, None, "#W1", s)
    assert not z["choices"] and not z.get("suggestible")
