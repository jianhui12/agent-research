"""从已验证账户的客户话语和工具回执产生一个待披露草案，不产生许可。"""
import re

from .op_policy import account, action, admissible, lookup, records, WRITES
from .suffix_binding import mentions


REVISION = re.compile(r"\b(?:actually|instead|rather|i meant|make that|correction)\b")
UNSAFE = re.compile(
    r"\b(?:not|never|except|don't|do not|unless|wait|if|without|or|keep|ignore|"
    r"stop|hold on|forget|nevermind|never mind|another order|other order|address|"
    r"different (?:card|payment|item|order)|other (?:card|payment|item)|no thanks)\b"
    r"|###stop###|^(?:no|nope)\b(?! longer needed)")


def _merge(turns, extract):
    """按字段归并。若变化无明确修订标志，不选时间上较晚的冲突值。"""
    value = None
    for text in turns:
        choices = set(extract(text))
        if len(choices) > 1:
            return None
        if choices:
            new = choices.pop()
            if value is not None and new != value and not REVISION.search(text):
                return None
            value = new
    return value


def _method(turns, methods, original):
    def choices(text):
        exact = {m for m in methods if mentions(text, m)}
        if re.search(r"\boriginal (?:payment|card|method|form of payment)\b|"
                     r"\b(?:same (?:card|payment method)|card i used)\b", text):
            exact.add(original)
        if exact:
            return exact
        if re.search(r"\b(?:gift_card|credit_card|paypal)_\w+", text):
            return {None}
        last = re.search(r"\b(?:ending(?: in)?|last four(?: digits)?)\s*(\d{4})\b", text)
        if last:
            return {m for m, d in methods.items()
                    if str(d.get("last_four", "")) == last[1]} or {None}
        sources = {src for src, pattern in (
            ("gift_card", r"\bgift card\b"), ("credit_card", r"\bcredit card\b"),
            ("paypal", r"\bpaypal\b")) if re.search(pattern, text)}
        if sources:
            return {m for m, d in methods.items() if d.get("source") in sources} or {None}
        return set()
    return _merge(turns, choices)


def _new_sku(h, turns, item):
    """同一产品目录按明确属性逐字段合并。重复规格、无货或多解都不猜。"""
    pid = item["product_id"]
    read = action("get_product_details", product_id=pid)
    cat = next((r for a, r in reversed(list(records(h))) if a == read), None)
    if not isinstance(cat, dict) or cat.get("product_id") != pid:
        return None
    variants = cat.get("variants", {})
    constraints = {}
    revisions = {s for s in turns if REVISION.search(s)}
    for attr in item["options"]:
        values = {str(v["options"][attr]).lower() for v in variants.values()
                  if attr in v.get("options", {})}
        def match(text):
            return {v for v in values if mentions(text, v)}
        if any(match(t) for t in turns):
            revisions.difference_update(t for t in turns if match(t))
            selected = _merge(turns, match)
            if selected is None:
                return None
            constraints[attr] = selected
    if not constraints or revisions:
        return None
    pool = [(k, v) for k, v in variants.items() if v.get("available") is True
            and all(str(v["options"].get(f, "")).lower() == c for f, c in constraints.items())]
    if len(pool) == 1 and pool[0][0] != item["item_id"]:
        return pool[0]


def _funded(method, amount):
    if method.get("source") != "gift_card":
        return True
    return (type(method.get("balance")) in (int, float)
            and type(amount) in (int, float) and method["balance"] >= amount)


def bind(h):
    """Return a candidate for fresh disclosure. None leaves control with the caller."""
    uid, _, orders = lookup(h)
    profile = account(h)
    if not uid or not orders:
        return None
    # 新写入以后只取新提出的需求，不把先前完成或失败的操作再次编入计划。
    start = max((i+1 for i, (role, a) in enumerate(h)
                 if role == "agent" and a["name"] in WRITES), default=0)
    turns = [s.lower().replace("’", "'").strip() for r, s in h[start:] if r == "customer"]
    if not turns or any(UNSAFE.search(s) for s in turns):
        return None
    text = " ".join(turns)
    ids = {"#" + x.upper() for x in re.findall(r"\b(w\d+)\b", text)}
    allowed = set(profile.get("orders", []))
    choices = ids or allowed
    if len(choices) != 1:
        return None
    oid = choices.pop()
    if oid not in orders or (allowed and oid not in allowed):
        return None
    if any(a["name"] in WRITES and a["kwargs"].get("order_id") == oid for a, _ in records(h)):
        return None
    order = orders[oid]
    intents = {k for k, p in (
        ("cancel", r"\bcancel(?:lation)?\b"), ("return", r"\breturn(?:ing)?\b"),
        ("exchange", r"\b(?:exchange|swap|replace)\b"),
        ("modify", r"\b(?:modify|change|switch|update)\b")) if re.search(p, text)}
    if len(intents) != 1:
        return None
    intent = intents.pop()
    if intent == "cancel":
        def reasons(s):
            if re.search(r"\b(?:by mistake|mistakenly|accidentally|by accident)\b", s):
                yield "ordered by mistake"
            if re.search(r"\bno longer (?:need(?:ed)?|want(?:ed)?)\b", s):
                yield "no longer needed"
        if any(REVISION.search(s) and not list(reasons(s)) for s in turns):
            return None
        reason = _merge(turns, reasons)
        a = action("cancel_pending_order", order_id=oid, reason=reason)
        return a if reason and admissible(h, a) else None

    payments = order.get("payment_history", [])
    if len(payments) != 1 or payments[0].get("transaction_type") != "payment":
        return None
    original = payments[0]["payment_method_id"]
    methods = profile.get("payment_methods", {})
    pm = _method(turns, methods, original)
    if pm is None or pm not in methods:
        return None
    selected = [x for x in order["items"] if mentions(text, x["name"])]
    if intent in ("modify", "return") and any(
            REVISION.search(s) and _method([s], methods, original) is None for s in turns):
        # 商品规格修订交由目录约束单独处理。
        if intent == "return" or not selected:
            return None
    if intent == "modify" and re.search(
            r"\b(?:change|modify|switch|update) (?:my |the |this |order's )?"
            r"(?:payment|credit card|card)\b", text):
        if selected or pm == original or not _funded(methods[pm], payments[0].get("amount")):
            return None
        a = action("modify_pending_order_payment", order_id=oid, payment_method_id=pm)
        return a if admissible(h, a) else None
    all_items = bool(re.search(r"\b(?:all (?:the )?items|everything|entire order|whole order)\b", text))
    if all_items and intent == "return" and not selected:
        selected = order["items"]
    elif (intent == "return" and len(selected) == 2 and not all_items
          and len({it["name"] for it in selected}) == 2
          and any(re.search(r"\breturn both\b", t)
                  and all(mentions(t, it["name"]) for it in selected) for t in turns)):
        # 同一句明确列举两件。绝不把历史中分别提及的两个名称自动并单。
        pass
    elif len(selected) != 1 or all_items or re.search(r"\b(?:both|also|another item)\b", text):
        return None
    if not selected:
        return None
    args = dict(order_id=oid, item_ids=[x["item_id"] for x in selected], payment_method_id=pm)
    if intent == "return":
        if pm != original and methods[pm].get("source") != "gift_card":
            return None
        a = action("return_delivered_order_items", **args)
    else:
        result = _new_sku(h, turns, selected[0])
        if not result:
            return None
        sku, v = result
        if methods[pm].get("source") == "gift_card":
            old, new = selected[0].get("price"), v.get("price")
            if not all(type(x) in (int, float) for x in (new, old)):
                return None
            if not _funded(methods[pm], round(new-old, 2)):
                return None
        name = "exchange_delivered_order_items" if intent == "exchange" else "modify_pending_order_items"
        a = action(name, new_item_ids=[sku], **args)
    return a if admissible(h, a) else None
