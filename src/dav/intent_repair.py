"""按公开回执定位缺口。只处理已被拦截的草案，不能改变授权条件。"""
from collections import Counter
import re

from .intent_bind import UNSAFE
from .intent_policy import Intent
from .intent_scope import SCHEMA, ticket
from .op_policy import account, lookup, product_gap, records, WRITES, say
from .suffix_binding import mentions


MODES = {"v32": "v31", "direct32": "direct31", "ask32": "v31", "reset32": "reset31"}


def ids(raw):
    """仅修复数字或单值容器。保留前导零，拒绝浮点、布尔和逗号拼接。"""
    seq = raw if isinstance(raw, list) else [raw]
    if seq and all((type(x) is int and x >= 0) or
                   (type(x) is str and re.fullmatch("[0-9]+", x)) for x in seq):
        return [str(x) for x in seq]


def canonical(h, a, order):
    """同一交易内恢复类型或消解产品号。调用者须另行重验完整票据。"""
    kw = a["kwargs"]
    if set(kw) != SCHEMA.get(a["name"]) or not a["name"].endswith("_items"):
        return
    oid = kw["order_id"]
    if any(b["name"] in WRITES and b["kwargs"].get("order_id") == oid for b, _ in records(h)):
        return
    start = max((i+1 for i, (r, x) in enumerate(h) if r == "agent" and x["name"] in WRITES), default=0)
    turns = [s.lower().strip().replace("’", "'") for r, s in h[start:] if r == "customer"]
    if not turns or any(UNSAFE.search(t) for t in turns):
        return
    text = " ".join(turns)
    said = {"#"+x.upper() for x in re.findall(r"\b(w\d+)\b", text)}
    if (said or set(account(h).get("orders", []))) != {oid}:
        return
    old = ids(kw["item_ids"])
    if not old:
        return
    items = order["items"]
    if not Counter(old) <= Counter(x["item_id"] for x in items):
        # 混用产品号与订单条目号时，要求只买过一件且被明确点名。
        chosen = [x for x in items if [x["product_id"]] == old]
        if (len(chosen) != 1 or not mentions(text, chosen[0]["name"])
                or any(mentions(text, x["name"]) for x in items if x is not chosen[0])):
            return
        old = [chosen[0]["item_id"]]
    trial = dict(a, kwargs=dict(kw, item_ids=old))
    if "new_item_ids" in kw:
        new = ids(kw["new_item_ids"])
        if not new or len(new) != len(old):
            return
        trial["kwargs"]["new_item_ids"] = new
    return trial


class Repair(Intent):
    def __init__(self, name, *args):
        super().__init__(MODES[name], *args)
        self.questions_only = name == "ask32"

    def recover(self, h, a):
        def clarify(field, text):
            self.note("target_ask", index=len(h), field=field)
            return say(text)
        uid, _, orders = lookup(h)
        if not uid:
            return clarify("identity", "What is the email address on your account so I can verify your identity?")
        kw, name = a["kwargs"], a["name"]
        oid = kw.get("order_id")
        if name == "modify_user_address":
            return clarify("address", "What complete new shipping address should I use on your account?")
        if not isinstance(oid, str) or oid not in orders or oid not in account(h).get("orders", []):
            return clarify("order", "Which order on your verified account should I check?")
        order = orders[oid]
        if order["status"] != ("delivered" if "delivered" in name else "pending"):
            return clarify("status", "This operation is unavailable for that order's current status. "
                           "Which order and change did you intend?")
        if not self.questions_only:
            b = canonical(h, a, order)
            if b:
                read = product_gap(h, b)
                if read:
                    self.note("recover_read", index=len(h))
                    return read
                if ticket(h, b):
                    return b
        if name == "cancel_pending_order":
            return clarify("reason", "Was this ordered by mistake or is it no longer needed?")
        if name.endswith("_address"):
            return clarify("address", "What complete shipping address should I use for this order?")
        if name.endswith("_items"):
            old = ids(kw.get("item_ids"))
            if not old or not Counter(old) <= Counter(x["item_id"] for x in order["items"]):
                return clarify("items", "Which exact items on this order should I include? Please list them together.")
            if "new_item_ids" in SCHEMA[name] and kw.get("payment_method_id") in list(
                    account(h).get("payment_methods", {})):
                return clarify("variants", "Which replacement specifications do you want for each item on this order?")
        if name.startswith("return_"):
            return clarify("refund", "Should the refund go to your original payment method or a specific gift card?")
        return clarify("method", "Which eligible payment method on your account should I use?")


def make(name, *args):
    if name == "guard32":
        from .intent_guard import Guard
        return Guard("v32", *args)
    if name not in MODES:
        raise ValueError("unknown repair arm")
    return Repair(name, *args)
