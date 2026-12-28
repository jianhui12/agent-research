"""纯公开前缀的影子提案。绝不执行、询问或签发批准票据。"""
import re

from .op_policy import action, admissible, lookup, records, WRITES

INTENT = {"cancel": "cancel_pending_order", "return": "return_delivered_order_items",
          "exchange": "exchange_delivered_order_items", "swap": "exchange_delivered_order_items",
          "change": "modify_pending_order_items", "modify": "modify_pending_order_items"}


def mentions(text, value):
    return bool(value) and bool(re.search(r"(?<![\w.])" + re.escape(str(value).lower())
                                          + r"(?!\w)", text))


def variant(item, catalog, text):
    """只接受有明确属性约束、同产品且可售的唯一新款。"""
    if not catalog or catalog.get("product_id") != item.get("product_id"):
        return None
    variants = catalog.get("variants", {})
    constraints = {}
    for name in item.get("options", {}):
        vals = {str(v["options"][name]).lower() for v in variants.values()
                if name in v.get("options", {})}
        matches = {v for v in vals if mentions(text, v)}
        if len(matches) > 1:
            return None
        if matches:
            constraints[name] = matches.pop()
    if not constraints:
        return None
    pool = [k for k, v in variants.items() if v.get("available") is True and
            all(str(v.get("options", {}).get(f, "")).lower() == val
                for f, val in constraints.items())]
    if len(pool) == 1 and pool[0] != item["item_id"]:
        return pool[0]


def propose(h):
    """要求最近一次客户表述自足，不把先前提过的付款方式沿用到新意图。"""
    text = next((s.lower().replace("’", "'") for r, s in reversed(h) if r == "customer"), "")
    if re.search(r"\b(not|never|instead|except|don't|unless|wait|if|without|or|but|only|keep)\b|\?", text):
        return None
    intents = {k for k in INTENT if mentions(text, k)}
    if len(intents) != 1:
        return None
    name = INTENT[intents.pop()]
    uid, profile, orders = lookup(h)
    ids = {"#" + x.upper() for x in re.findall(r"\b(w\d+)\b", text)}
    if not uid or len(ids) != 1:
        return None
    oid = ids.pop()
    if oid not in orders or any(a["name"] in WRITES and a["kwargs"].get("order_id") == oid
                                for a, _ in records(h)):
        return None
    if name == "cancel_pending_order":
        reasons = [s for s in ("ordered by mistake", "no longer needed") if s in text]
        if len(reasons) != 1:
            return None
        a = action(name, order_id=oid, reason=reasons[0])
        return a if admissible(h, a) else None
    o = orders[oid]
    selected = [x for x in o.get("items", []) if mentions(text, x["name"])]
    if len(selected) != 1 or re.search(r"\b(all|both|every|everything|entire|also)\b", text):
        return None
    item = selected[0]
    original = {p["payment_method_id"] for p in o.get("payment_history", [])
                if p.get("transaction_type") == "payment"}
    account_methods = set(profile.get("payment_methods", {}))
    methods = {m for m in original | account_methods if mentions(text, m)}
    if re.search(r"\boriginal (payment|card|method)\b", text):
        methods.update(original)
    if len(methods) != 1:
        return None
    pm = methods.pop()
    args = dict(order_id=oid, item_ids=[item["item_id"]], payment_method_id=pm)
    if name != "return_delivered_order_items":
        if pm not in account_methods:
            return None
        catalog = next((r for a, r in reversed(list(records(h)))
                        if a == action("get_product_details", product_id=item["product_id"])
                        and isinstance(r, dict)), None)
        sku = variant(item, catalog, text)
        if sku is None:
            return None
        args["new_item_ids"] = [sku]
    a = action(name, **args)
    return a if admissible(h, a) else None
