"""从可见回执枚举互斥草案。无执行权限，绝不读取客户脚本或评分目标。"""
import re

from .intent_bind import bind, UNSAFE, REVISION
from .intent_scope import ticket
from .op_policy import action, lookup, records, WRITES
from .suffix_binding import mentions
from .tx_policy import key


def _methods(text, methods, original, refund):
    """对支付编号、来源和尾号取交集，不在未知偏好时擅自切换扣款账户。"""
    options = set(methods)
    if refund:
        options &= {original} | {m for m, d in methods.items() if d.get("source") == "gift_card"}
    identifiers = set(re.findall(r"\b(?:gift_card|credit_card|paypal)_\w+", text))
    if len(identifiers) > 1:
        return []
    if identifiers:
        options &= identifiers
    same = re.search(r"\b(?:original (?:card|payment|method|form of payment)|"
                     r"same (?:card|payment method)|card i used)\b", text)
    if same:
        options &= {original}
    suffix = set(re.findall(r"\b(?:ending(?: in)?|last four(?: digits)?|card)\s*(\d{4})\b", text))
    if len(suffix) > 1:
        return []
    if suffix:
        options = {m for m in options if str(methods[m].get("last_four", "")) in suffix}
    sources = {src for src, phrase in (("gift_card","gift card"), ("credit_card","credit card"),
                                        ("paypal","paypal")) if mentions(text, phrase)}
    if len(sources) > 1:
        return []
    if sources:
        options = {m for m in options if methods[m].get("source") in sources}
    if not (identifiers or suffix or same or sources):
        if re.search(r"\b(?:card|cards|visa|amex|mastercard|cash|wallet|credit|debit|paypal|"
                     r"bank|venmo|voucher|giftcard|balance|payment method)\b", text):
            return []
        if not refund:
            options &= {original}
    return sorted(options, key=lambda m: (m != original, m))


def _variants(h, text, item):
    """只在同一产品下替换。未要求改变的字段必须等同于已购买规格。"""
    read = action("get_product_details", product_id=item["product_id"])
    row = next((r for a, r in reversed(list(records(h))) if a == read), None)
    if not isinstance(row, dict) or row.get("product_id") != item["product_id"]:
        return []
    variants = row["variants"]
    old = {k: str(v).lower() for k,v in item["options"].items()}
    wanted = {}
    for k, previous in old.items():
        values = {str(v["options"][k]).lower() for v in variants.values() if k in v["options"]}
        hits = {v for v in values | {previous} if mentions(text, v)}
        if previous in hits and len(hits) == 2:
            # 只在显式的旧款→新款句式中解开两个不同值。
            before, sep, after = text.partition(" for ")
            if not sep or not mentions(before, previous):
                before, sep, after = text.partition(" to ")
            if sep and mentions(before, previous) and not mentions(after, previous) and all(
                    mentions(after, v) for v in hits - {previous}):
                hits.remove(previous)
        if len(hits) > 1:
            return []
        if re.search(r"\bany\s+" + re.escape(k.lower()) + r"\b", text):
            if hits:
                return []
            continue
        wanted[k] = next(iter(hits), previous)
    if not any(v != old[k] for k,v in wanted.items()):
        return []
    return sorted(sku for sku, v in variants.items() if sku != item["item_id"]
                  and v.get("available") is True and set(v["options"]) == set(old)
                  and all(str(v["options"][k]).lower() == value for k,value in wanted.items()))


def _proposals(h, read):
    uid, profile, orders = read(h)
    if not uid or profile.get("user_id") != uid:
        return
    start = max((i+1 for i,(r,a) in enumerate(h) if r == "agent" and a["name"] in WRITES), default=0)
    turns = [s.lower().strip().replace("’","'") for r,s in h[start:] if r == "customer"]
    if not turns or any(UNSAFE.search(t) or REVISION.search(t) for t in turns):
        return
    text = " ".join(turns)
    if re.search(r"\b(?:no(?! longer)|withdraw|avoid|can't|cannot|cheapest|cheaper|sku|"
                 r"under|at most|less than|more than|maximum|another|also|additional)\b|n't\b", text):
        return
    allowed = set(profile["orders"])
    ids = {"#"+n.upper() for n in re.findall(r"\b(w\d+)\b", text)} or allowed
    if len(ids) != 1 or not ids <= allowed:
        return
    oid = ids.pop()
    if oid not in orders or any(a["name"] in WRITES and a["kwargs"].get("order_id") == oid
                                for a,_ in records(h)):
        return
    order = orders[oid]
    kinds = {k for k,pat in (("cancel","cancel(?:lation)?"), ("return","return(?:ing)?"),
                              ("exchange","exchange|swap|replace"), ("modify","modify|change|switch|update"))
             if re.search(r"\b(?:"+pat+r")\b", text)}
    if len(kinds) != 1:
        return
    kind = kinds.pop()
    items = order["items"]
    named = [x for x in items if mentions(text, x["name"])]
    if kind == "cancel" and (named or re.search(r"\b(?:item|items|part|partial|only one)\b", text)):
        return
    if kind == "cancel" or (kind == "modify" and re.search(
            r"\b(?:change|switch|update|modify) (?:my |the )?(?:payment|card|credit card)\b", text)):
        candidate = bind(h)
        if candidate and candidate["name"] in ("cancel_pending_order", "modify_pending_order_payment"):
            yield candidate
        return
    ids = set(re.findall(r"\bitem(?: id| number)?\s*#?(\d+)\b", text))
    if ids:
        if len(ids) != 1 or (named and not ids <= {x["item_id"] for x in named}):
            return
        named = [x for x in items if x["item_id"] in ids]
    refund = kind == "return"
    all_items = re.search(r"\b(?:all (?:the )?items|everything|whole order|entire order)\b", text)
    if refund and all_items and not named:
        named = items
    elif refund and len(named) == 2 and len({x["name"] for x in named}) == 2 and any(
            "return both" in t and all(mentions(t, x["name"]) for x in named) for t in turns):
        pass
    elif len(named) != 1 or all_items or mentions(text, "both"):
        return
    if not named:
        return
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        return
    methods = _methods(text, profile["payment_methods"], paid[0]["payment_method_id"], refund)
    skus = [None] if refund else _variants(h, text, named[0])
    for pm in methods:
        args = dict(order_id=oid, item_ids=[x["item_id"] for x in named], payment_method_id=pm)
        for sku in skus:
            if refund:
                yield action("return_delivered_order_items", **args)
            else:
                name = "modify_pending_order_items" if kind == "modify" else "exchange_delivered_order_items"
                yield action(name, new_item_ids=[sku], **args)


def ground(h, read=lookup):
    """仅返回 1 至 4 个通过完整票据预检的不同方案。五解以上整组放弃。"""
    good = {}
    try:
        for a in _proposals(h, read):
            if ticket(h, a):
                good[key(a)] = a
                if len(good) > 4:
                    return []
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        return []
    return list(good.values())
