"""v33 区分多件订单与有具体迹象的范围不明。"""
import re
from .intent_guard import Guard
from .op_policy import lookup, words
from .suffix_binding import mentions


def unresolved(h, oid):
    text = words(h).lower()
    if re.search(r"\b(also|another|other|several|multiple|first|and then|one more|both)\b", text):
        return True
    order = lookup(h)[2].get(oid, {})
    items = order.get("items", [])
    selected = [x for x in items if mentions(text, x["name"]) or mentions(text, x["item_id"])]
    return len(items) > 1 and len(selected) != 1


class Brief(Guard):
    def __init__(self, arm, *args):
        super().__init__("v32", *args)
        self.form_arm = arm
        self.brief = arm != "long33"
        if arm == "direct33":
            self.mode = "direct31"

    def ask(self, h, left, oid, name, proposal):
        if self.form_arm in ("v33", "long33") and not unresolved(h, oid):
            self.note("scope_resolved", index=len(h))
            return
        return super().ask(h, left, oid, name, proposal)


def make(name, *args):
    if name not in {"v33","direct33","long33","broad33"}:
        raise ValueError("unknown brief arm")
    return Brief(name, *args)
