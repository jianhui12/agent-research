"""核验相邻长句许可。只能验证现有披露，不选择交易或改变票据。"""
from collections import Counter
from decimal import Decimal, DecimalException
import json
import re


CANCEL = "cancel_pending_order"
RETURN = "return_delivered_order_items"
START = r"(?i:yes, i authorize the )"
END = r"[.!]?(?: (?i:thank you(?: for your assistance)?)[.!]?)?"
METHOD = r"(?:credit_card|paypal|gift_card)_[0-9]+"
UNSAFE_NAME = re.compile(r"\b(?:if|unless|only|not|except|without|instead|stop|refuse|"
                         r"cancel|authorize|but|or|and|no|never|wait)\b", re.I | re.ASCII)


def _object(entries):
    obj = dict(entries)
    if len(entries) != len(obj):
        raise ValueError("duplicate evidence key")
    return obj


def _record(history, t, key, name, kwargs):
    i, = t["source"][key]
    if (type(i) is not int or not 1 <= i < len(history)
            or tuple(history[i-1]) != ("agent", dict(name=name, kwargs=kwargs))
            or history[i][0] != "tool"):
        raise ValueError("missing direct tool evidence")
    return json.loads(history[i][1], object_pairs_hook=_object, parse_float=Decimal)


def _goods(order, selected, amount):
    rows = order["items"]
    by_id = {x["item_id"]: x for x in rows}
    if (len(by_id) != len(rows) or not 1 <= len(selected) <= 3
            or len(set(selected)) != len(selected)):
        raise ValueError("duplicate or invalid items")
    counts = Counter(x["name"].casefold() for x in rows)
    labels, prices = [], []
    for code in selected:
        item = by_id[code]
        name = item["name"]
        if (not re.fullmatch(r"[0-9]+", code)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 -]{0,79}", name)
                or UNSAFE_NAME.search(name) or name != name.strip()):
            raise ValueError("item unclear")
        suffix = r" \(" + re.escape(code) + r"\)"
        if counts[name.casefold()] == 1:
            suffix = "(?:" + suffix + ")?"
        labels.append(r"(?:(?i:the) )?" + re.escape(name) + suffix)
        prices.append(amount(item["price"]))
    if len(labels) == 1:
        listing = labels[0]
    else:
        listing = ", ".join(labels[:-1]) + r"(?:, |,? (?i:and) )" + labels[-1]
    return listing, sum(prices)


def _match(h, t):
    # 仅在运行时取纯构造函数，绝不递归调用 valid。
    from .intent_scope import amount, ticket
    from .op_policy import WRITES

    if (len(h) < 3 or t["index"] != len(h)-2 or tuple(h[-2]) != ("agent", t["ask"])
            or len(h[-1]) != 2 or h[-1][0] != "customer"):
        return False
    raw = h[-1][1]
    if not isinstance(raw, str) or not raw.isascii() or not raw.isprintable() or len(raw) > 1024:
        return False
    if any((role == "customer" and "###stop###" in value.lower())
           or (role == "agent" and value["name"] in WRITES) for role, value in h):
        return False
    a = t["action"]
    op, kw = a["name"], a["kwargs"]
    history = h[:-2]
    if op not in (CANCEL, RETURN) or ticket(history, a, t.get("form", "full")) != t:
        return False
    oid = kw["order_id"]
    if not re.fullmatch(r"#W[0-9]+", oid):
        return False
    order = _record(history, t, "order_id", "get_order_details", dict(order_id=oid))
    uid = order["user_id"]
    profile = _record(history, t, "profile", "get_user_details", dict(user_id=uid))
    if (order["order_id"] != oid or profile.get("user_id", uid) != uid
            or not isinstance(profile["orders"], list) or oid not in profile["orders"]
            or not isinstance(order["items"], list) or not order["items"]):
        return False
    paid, = order["payment_history"]
    pm = paid["payment_method_id"]
    method = profile["payment_methods"][pm]
    if (paid["transaction_type"] != "payment" or not re.fullmatch(METHOD, pm)
            or method.get("id", pm) != pm or method["source"] != pm.rsplit("_", 1)[0]):
        return False
    charged = amount(paid["amount"])
    if op == CANCEL:
        total = charged
        body = (r"(?i:cancellation of order )" + re.escape(oid) +
                r"(?i: and (?:the |a )?full refund of USD )" + re.escape(f"{total:.2f}") +
                r"(?i: to )" + re.escape(pm))
    else:
        if kw["payment_method_id"] != pm:
            return False
        items, total = _goods(order, kw["item_ids"], amount)
        usd = re.escape(f"{total:.2f}")
        item_total = r"(?: \((?i:item total USD )" + usd + r"\))?"
        order_id = "(?i:order )" + re.escape(oid)
        head = (r"(?i:return )(?:"
                + "(?i:of )" + items + item_total + "(?i: from )" + order_id
                + "|(?i:on )" + order_id + "(?i: for )" + items + item_total + ")")
        body = (head + r",? (?i:with (?:a |the )?refund)(?:(?i: of USD )" + usd +
                r")?(?i: to )" + re.escape(pm))
    return 0 < total <= charged and re.fullmatch(START + body + END, raw, flags=re.ASCII) is not None


def detailed(h, t):
    """仅对原始相邻客户陈述进行全句匹配。缺证、冲突、不支持的类型一律拒绝。"""
    try:
        return _match(h, t)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError,
            DecimalException, RecursionError, OverflowError):
        return False
