"""Open questions create evidence, never a write permission."""
import re

from .conflict_preference import Preference
from .intent_brief import Brief
from .intent_guard import adjacent, withdrawal
from .intent_scope import ticket, valid
from .open_intake import intake, target
from .open_space import build_space
from .op_policy import lookup, records, say, WRITES
from .tx_policy import key, receipt


FIELDS = {
    "operation": "What would you like me to do with your order? Describe the full change in your own words.",
    "item": "Which items should I include? Please name all the items you want changed together.",
    "reason": "What is the reason you want to cancel the order?",
    "payment": "Which payment or refund method should I use? Please identify the method on your account.",
    "variant": "What would you like in place of the original item? Please describe the features you want changed and anything you want kept the same.",
    "order": "Which order on your account would you like me to work on?",
    "other": "What exactly would you like me to do? Please include the items and any conditions that matter to you."
}
BROAD = ("What is your full request for this order? Include the items, any replacement preferences, "
         "payment details or cancellation reason that apply.")
ARMS = {"passive37", "one37", "fixed37", "freeze37", "v37"}


class Front(Brief):
    def preflight(self, h):
        return intake(h) or super().preflight(h)


class Open(Brief):
    def __init__(self, arm, *args):
        super().__init__("v33", *args)
        self.variant = arm
        self.waiting = None
        self.anchor = None

    def memory(self):
        return super().memory() + [self.waiting, self.anchor]

    def ask(self, *args):
        # Scope is determined before issuing, never between disclosure and approval.
        return None

    def plan(self, h, prior):
        return build_space(h, prior)

    def clarify(self, h, left, field, choices):
        if (not field or self.variant == "passive37" or field in self.asked or len(self.asked) >= 3
                or left() < 4 or 18-len(h)//2 < 4):
            return
        if self.variant == "one37" and self.asked:
            return
        self.waiting = len(h)
        self.asked.add(field)
        if self.anchor is None and choices:
            self.anchor = choices
        self.note("open_ask", index=len(h), field=field)
        return say(BROAD if self.variant == "one37" else FIELDS[field])

    def fallback(self, h, left, space):
        # A model may propose but can never directly dispatch a write.
        a = self.actor(h, left)
        self.record_candidate(h, "draft", a)
        name, kw = a["name"], a["kwargs"]
        if name == "respond":
            return a
        if name == "get_product_details":
            oid = target(h)
            items = lookup(h)[2].get(oid, {}).get("items", [])
            if any(x["product_id"] == kw.get("product_id") for x in items) and not any(
                    b == a for b, _ in records(h)):
                return a
        if (name in WRITES and target(h) and kw.get("order_id") == target(h)
                and name == space["operation"] and ticket(h, a)
                and (not space["choices"] or a in space["choices"])
                and not self.expired and not self.waiting):
            return self.finalize(h, left, a)
        self.note("blocked", index=len(h))
        return self.pause()

    def run(self, h, left):
        if self.paused:
            return self.pause()
        latest = h[-1][1] if h[-1][0] == "customer" else ""
        if withdrawal(latest) or any(r == "customer" and "###STOP###" in x for r,x in h):
            if self.ticket:
                self.note("invalidated", index=len(h))
            self.note("withdrawn", index=len(h))
            self.ticket = self.expired = self.waiting = None
            return self.pause()
        if self.ticket:
            old, self.ticket = self.ticket, None
            if valid(h, old):
                self.expired = None
                self.note("redeem", index=len(h))
                return old["action"]
            self.note("invalidated", index=len(h))
            if self.variant == "freeze37" or not adjacent(h, old):
                return self.pause()
            self.expired = old
            self.anchor = None
            self.asked.clear()
        if h[-1][0] == "tool" and h[-2][1]["name"] in WRITES:
            msg = receipt(h)
            if msg:
                self.note("receipt")
                return msg
            return self.pause()
        if any(a["name"] in WRITES for a, _ in records(h)):
            return self.pause()

        read = getattr(self, "advance", intake)(h)
        if read:
            if read["name"] == "respond":
                self.waiting = None
            return read
        prior = self.expired["action"] if self.expired else None
        space = self.plan(h, prior)
        if space["read"]:
            return space["read"]
        choices, field = space["choices"], space["missing"]
        fixed = self.variant == "fixed37" and self.anchor is not None
        if fixed:
            choices = [a for a in choices if a in self.anchor]
        self.note("space", index=len(h), choices=choices, missing=field, prior=prior)
        for a in choices:
            self.record_candidate(h, "alt", a)
        answered, self.waiting = self.waiting, None
        if answered is not None:
            reply = h[answered+1] if len(h)>answered+1 else None
            if not reply or reply[0] != "customer" or not reply[1]:
                return self.pause()
            self.note("rebuild", index=len(h), asked=answered)
            if re.fullmatch(r"(yes|ok|okay|sure|yep)[. !]*", reply[1].strip(), re.I):
                return self.pause()
        if fixed and not choices:
            return self.pause()
        if not field and len(choices)==1:
            return self.finalize(h, left, choices[0])
        return self.clarify(h, left, field, choices) or self.fallback(h, left, space)


def make(arm, *args):
    if arm == "proto37":
        return Preference("v34", *args)
    if arm == "front37":
        return Front("v33", *args)
    if arm not in ARMS:
        raise ValueError(arm)
    return Open(arm, *args)
