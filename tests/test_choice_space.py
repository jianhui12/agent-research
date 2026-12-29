"""根据已认证对话和可见工具输出生成条件交叉集。"""
from copy import deepcopy
import json
import pytest

from dav.choice_space import expand, _domain
from dav.intent_probe import prefix, CARD, GIFT
from dav.intent_scope import ticket, valid
from dav.link_bundle import bundle
from dav.op_policy import action, say
from dav.pre_joint import improve
from dav.pre_clauses import refine


def variant(color, size, price, stock=True):
    return dict(price=price, available=stock, options=dict(color=color, size=size))


def history(request="Modify Travel Lamp and Desk Fan.", status="pending", count=2, extra=0):
    h = prefix()
    h[0] = "customer", request
    order = json.loads(h[-1][1])
    order["status"] = status
    cats = []
    for i, x in enumerate(order["items"]):
        x.update(name=("Travel Lamp", "Desk Fan")[i], options=dict(color="white", size="small"))
        price = x["price"]
        rows = [variant("white", "small", price), variant("blue", "small", price+1),
                variant("blue", "large", price+8), variant("red", "large", price+19),
                variant("pink", "small", price, False)]
        rows += [variant("v"+str(j), "large", price+2) for j in range(extra)]
        variants = {str(int(x["item_id"])+100*j): r for j, r in enumerate(rows)}
        cats.append(dict(product_id=x["product_id"], variants=variants))
    h[-1] = "tool", json.dumps(order)
    for cat in cats[:count]:
        req = action("get_product_details", product_id=cat["product_id"])
        h += [("agent", req), ("tool", json.dumps(cat))]
    return h


def old(h, prior=None):
    base = bundle(h, prior, "#W1")
    return refine(h, prior, "#W1", improve(h, prior, "#W1", base))


def solve(h, prior=None):
    return expand(h, prior, "#W1", old(h, prior))


@pytest.mark.parametrize("request_text,status", [
    ("Modify Travel Lamp and Desk Fan.", "pending"),
    ("Exchange Travel Lamp and Desk Fan.", "delivered"),
])
def test_empty_target_has_questions_but_no_suggestion(request_text, status):
    h = history(request_text, status)
    saved = deepcopy(h)
    z = solve(h)
    assert saved == h
    assert z["missing"] == "variant" and not z["suggestible"]
    assert z["width"] == len(z["choices"]) == 9
    assert all(ticket(h, a) and a["kwargs"]["payment_method_id"] == CARD for a in z["choices"])
    assert z["profiles"] == [{"color": "unknown", "size": "unknown"}]*2
    assert [q["kind"] for q in z["queries"]] == ["field"]*4 + ["joint"]
    assert len(set(z["queries"][-1]["groups"])) == 9
    for q in z["queries"][:-1]:
        assert len(q["groups"]) == 9 and len(set(q["groups"])) == 2
        assert "pink" not in q["prompt"]
    assert "Travel Lamp" in z["prompt"] and "Desk Fan" in z["prompt"]


def test_single_stock_value_does_not_complete_an_unknown_field():
    h = history("Modify Travel Lamp to red.")
    z = solve(h)
    assert len(z["choices"]) == 1 and z["suggestible"]
    assert z["missing"] == "variant" and z["profiles"] == [{"color":"fixed","size":"unknown"}]
    assert z["queries"][0]["groups"] == [0] and "size" in z["queries"][0]["prompt"]
    a = z["choices"][0]
    assert not valid(h, ticket(h, a))


def test_joint_reply_and_change_require_another_disclosure():
    h = history()
    z = solve(h)
    h += [("agent", say(z["prompt"])),
          ("customer", "Travel Lamp: color blue, size small. Desk Fan: color red, size large.")]
    a, = solve(h)["choices"]
    assert a["kwargs"]["new_item_ids"] == ["201", "402"]
    first = ticket(h, a, "brief")
    h += [("agent", first["ask"]), ("customer", "Actually, make the Desk Fan blue, size large.")]
    assert not valid(h, first)
    b, = solve(h, a)["choices"]
    assert b["kwargs"]["new_item_ids"] == ["201", "302"]
    second = ticket(h, b, "brief")
    assert second and second["scope"] != first["scope"] and not valid(h, second)


def test_joint_partition_after_balance_filtering():
    h = history("Modify Travel Lamp and Desk Fan. Use "+GIFT+".")
    z = solve(h)
    assert z["width"] == 9 and len(z["choices"]) == 3
    assert all(a["kwargs"]["payment_method_id"] == GIFT for a in z["choices"])
    assert len(z["queries"][-1]["groups"]) == len(set(z["queries"][-1]["groups"])) == 3


def test_limit_and_read_are_not_a_truncated_decision():
    h = history(count=1)
    before = old(h)
    assert before["read"] and expand(h, None, "#W1", before) is before
    z = solve(history(extra=6))
    assert z["width"] == 81 and not z["choices"] and not z["suggestible"]
    assert z["queries"] and not z["queries"][-1]["groups"]


@pytest.mark.parametrize("text", [
    "Stop.", "Yes. ###STOP###", "Only if the difference is below $3.",
    "Not the lamp.", "Return one item too.", "Use order #W2 instead.",
])
def test_new_reply_cannot_reuse_a_stale_space(text):
    h = history()
    s = old(h)
    h += [("agent", say(s["prompt"])), ("customer", text)]
    out = expand(h, None, "#W1", s)
    assert not out["choices"] and not out.get("suggestible")


def test_catalog_modes_keep_free_revise_and_block_unsupported():
    h = history()
    item = json.loads(h[6][1])["items"][0]
    cat = json.loads(h[8][1])["variants"]
    assert _domain(item, cat, ["blue, keep everything else the same"]) == (
        {"color":"fixed", "size":"keep"}, ["201"], True)
    assert _domain(item, cat, ["any color, size large"]) == (
        {"color":"free", "size":"fixed"}, ["301", "401"], True)
    assert _domain(item, cat, ["red, large", "actually blue"])[1] == ["301"]
    assert _domain(item, cat, ["blue", "keep the same size"])[1] == ["201"]
    for text in ("blue, red", "size large, color mysterious", "pink", "not blue"):
        assert not _domain(item, cat, [text])[1]
    cat["601"] = deepcopy(cat["201"])
    assert not _domain(item, cat, ["blue"])[1]


def test_no_change_to_resolved_or_blocked():
    h = history("Modify the Travel Lamp to blue, size large.")
    s = old(h)
    assert s["choices"] and not s["missing"]
    assert expand(h, None, "#W1", s) is s
    denied = dict(s, blocked=True, choices=[], missing="item")
    assert expand(h, None, "#W1", denied) is denied
