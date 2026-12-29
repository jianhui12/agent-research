"""Public transaction evidence and one-shot confirmation."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import re

from .op_policy import account, admissible, approval, assent, lookup, records, say, WRITES
from .tx_policy import linked_yes


ADDRESS = {"address1", "address2", "city", "state", "country", "zip"}
ITEMS = {"order_id", "item_ids", "payment_method_id"}
SCHEMA = {
    "cancel_pending_order": {"order_id", "reason"},
    "modify_pending_order_payment": {"order_id", "payment_method_id"},
    "modify_pending_order_address": ADDRESS | {"order_id"},
    "modify_user_address": ADDRESS | {"user_id"},
    "return_delivered_order_items": ITEMS,
    "exchange_delivered_order_items": ITEMS | {"new_item_ids"},
    "modify_pending_order_items": ITEMS | {"new_item_ids"},
}


def stamp(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def amount(x):
    v = Decimal(str(x))
    if not v.is_finite() or v < 0 or v != v.quantize(Decimal(".01")):
        raise ValueError("invalid monetary amount")
    return v


def scoped_turns(h, oid):
    turns = []
    for i, (role, s) in enumerate(h):
        if role != "customer" or approval(s) or assent(s):
            continue
        ids = {"#"+v.upper() for v in re.findall(r"\b(w\d+)\b", s, re.I)}
        if oid and ids and oid not in ids:
            continue
        turns.append((i, s.strip().casefold()))
    return turns


def _issue(h, a, form):
    if form in ("proof_close_offer","proof_close_renew"):
        t=_issue(h,a,"status")
        if not t or "new_item_ids" not in a["kwargs"]:
            return None
        first,sep,rest=t["ask"]["kwargs"]["content"].partition("\n1. Approval. May I ")
        body,end,_=rest.partition("? Please say yes to authorize or tell me what to change.")
        if not sep or not end or not body:
            return None
        lead="The previous proposal is void. Please review this revision. " if form.endswith("renew") else ""
        t.update(form=form,ask=say(
            lead+first+"\nStep 1 of 2: authorization. My complete proposal is to "+body+
            ".\nIs the entire list correct, and may I submit this exact transaction now? "
            "To authorize, reply 'Yes, please proceed'. To decline, say No. "
            "If anything is missing or incorrect, tell me what to revise instead.\n"
            "Step 2: I still need to submit it and check the store response. "
            "I will send you the actual result in my next message."))
        return t
    if form in ("proof_choice_status","proof_choice_fast","proof_choice_revised",
                "proof_review_fast","proof_review_retry"):
        t=_issue(h,a,form[6:])
        if t:
            t["form"]=form
        return t
    if form in ("review_offer","review_fast","review_retry","review_renew"):
        t = _issue(h,a,"status")
        if not t:
            return None
        text = t["ask"]["kwargs"]["content"]
        status, sep, rest = text.partition("\n1. Approval. May I ")
        body, end, _ = rest.partition("? Please say yes to authorize or tell me what to change.")
        if not sep or not body or not end:
            return None
        prior = {"review_retry":"I couldn't verify approval. The previous request is void. ",
                 "review_renew":"The previous proposal is void. Please review the revised details. "}
        review = prior.get(form,"") + status + "\nProposed action: " + body + ".\n"
        if form in ("review_fast","review_retry"):
            decision = ("I will send you the store result after submission. "
                        "Do you authorize this exact action? Reply with just Yes or No, "
                        "or describe any corrections.")
        else:
            decision = ("If anything has changed, please tell me what to revise. "
                        "I still need to submit your request and check the result with the store. "
                        "Do you authorize me to submit the action above now? "
                        "For approval reply with just Yes. To decline reply No.")
        t.update(form=form,ask=say(review+decision))
        return t
    if form in ("choice_status","choice_fast","choice_revised"):
        # All forms share the exact order, item list, effects, payment and one-shot warning.
        t = _issue(h, a, "status")
        if t:
            prompt = t["ask"]["kwargs"]["content"]
            prefix, sep, end = prompt.partition("Please say yes to authorize or tell me what to change.")
            if not sep or not end.startswith("\n2. Store response."):
                return None
            if form == "choice_revised":
                prefix = "The previous proposal is void. This is a new request. " + prefix
            footer = ("2. I will send the store result after submission." if form == "choice_fast"
                      else "2. Store result. Approval alone does not change the order. "
                           "I will submit only after approval and send the actual result in my next message.")
            t["ask"] = say(prefix + "Reply Yes to authorize, No to decline, or tell me what to revise.\n" + footer)
            t["form"] = form
        return t
    if form in ("verb_status","verb_pending","verb_revised"):
        # Same disclosure and version. Regenerate verb-bound tickets from the original history.
        result = _issue(h,a,form[5:])
        if result:
            result["form"] = form
        return result
    if form not in ("full", "brief", "dispatch", "verify", "pending", "revised", "status"):
        return None
    if set(a) != {"name", "kwargs"} or not h or any(
            role == "customer" and "###STOP###" in text for role, text in h):
        return None
    name, kw = a["name"], a["kwargs"]
    if name not in SCHEMA or not isinstance(kw, dict) or set(kw) != SCHEMA[name]:
        return None
    for k, value in kw.items():
        parts = value if k.endswith("_ids") else [value]
        if not isinstance(parts, list) or not parts or not all(
                isinstance(v, str) and (k == "address2" or v.strip()) and
                not re.search(r"[\r\n]|###STOP###", v) for v in parts):
            return None
    if not admissible(h, a):
        return None
    uid, _, orders = lookup(h)
    profile = account(h)
    oid, pm = kw.get("order_id"), kw.get("payment_method_id")
    if oid and "orders" in profile and oid not in profile["orders"]:
        return None
    turns = scoped_turns(h, oid)
    if not turns:
        return None
    source = {"intent": [i for i, _ in turns]}
    cert = dict(operation=name, identity=uid, intent=[s for _, s in turns], **kw)
    order = orders.get(oid, {})
    catalogs, origins = {}, {}
    for i, (role, req) in enumerate(h[:-1]):
        if role != "agent" or h[i+1][0] != "tool":
            continue
        op = req["name"]
        if op.startswith("find_user_id_") and h[i+1][1].strip() == uid:
            source["identity"] = [i+1]
            continue
        _, row = next(records(h[i:i+2]))
        if not isinstance(row, dict):
            continue
        if op == "get_product_details":
            pid = req["kwargs"].get("product_id")
            if pid and row.get("product_id") == pid:
                catalogs[pid], origins[pid] = row, i+1
        if op == "get_user_details" and req["kwargs"].get("user_id") == uid and row.get("user_id", uid) == uid:
            source["profile"] = [i+1]
        if oid and req["kwargs"].get("order_id") == oid and (op == "get_order_details" or op in WRITES):
            if row.get("order_id") != oid or row.get("user_id") != uid:
                return None
            order = row
            source["order_id"] = [i+1]
    if oid:
        if order.get("status") != ("delivered" if "delivered" in name else "pending"):
            return None
        cert["status"] = order["status"]
        source["status"] = source["order_id"]
    paid = order.get("payment_history", [])
    charge = Decimal(0)
    if name == "cancel_pending_order":
        if not paid or any(p["transaction_type"] != "payment" for p in paid):
            return None
        refunds = [f"USD {amount(p['amount']):.2f} to {p['payment_method_id']}" for p in paid]
        cert.update(payment=[p["payment_method_id"] for p in paid],
                    amount=[str(amount(p["amount"])) for p in paid], items=order.get("items", []))
        body = f"cancel all of order {oid} ({kw['reason']}) and refund " + ", ".join(refunds)
    elif name == "modify_pending_order_payment":
        if len(paid) != 1 or paid[0]["transaction_type"] != "payment" or paid[0]["payment_method_id"] == pm:
            return None
        old = paid[0]["payment_method_id"]
        charge = amount(paid[0]["amount"])
        cert.update(amount=str(charge), payment=[old, pm])
        body = f"switch order {oid} to {pm}, charge USD {charge:.2f} and refund USD {charge:.2f} to {old}"
    elif name.endswith("_address"):
        target = "the shipping address on order "+oid if oid else "the default address for account "+uid
        body = "change "+target+" to "+", ".join(
            kw[k] for k in ("address1", "address2", "city", "state", "zip", "country") if kw[k])
    else:
        by_id = {x["item_id"]: x for x in order["items"]}
        if not Counter(kw["item_ids"]) <= Counter(x["item_id"] for x in order["items"]):
            return None
        selected = [by_id[k] for k in kw["item_ids"]]
        cert.update(items=selected, payment=pm)
        names = [f"{x['name']} ({x['item_id']})" for x in selected]
        if name == "return_delivered_order_items":
            if not paid or (pm != paid[0]["payment_method_id"] and not pm.startswith("gift_card_")):
                return None
            total = sum(amount(x["price"]) for x in selected)
            cert["amount"] = str(total)
            body = (f"request a return on order {oid} for " + ", ".join(names)
                    + f" (item total USD {total:.2f}), with refund to {pm}")
        else:
            replacements, details, idx = [], [], []
            for label, old, sku in zip(names, selected, kw["new_item_ids"]):
                pid = old["product_id"]
                new = catalogs[pid]["variants"][sku]
                if sku == old["item_id"] or new.get("available") is not True:
                    return None
                charge += amount(new["price"]) - amount(old["price"])
                idx.append(origins[pid])
                replacements.append(new)
                attrs = ", ".join(f"{k} {v}" for k, v in sorted(new["options"].items()))
                details.append(f"{label} to {sku} ({attrs})")
            source["variants"] = idx
            cert.update(variants=replacements, amount=str(charge))
            verb = "request an exchange" if name.startswith("exchange") else "replace the items"
            price = (f"charge USD {charge:.2f} to {pm}" if charge > 0 else
                     f"refund USD {-charge:.2f} to {pm}" if charge < 0 else f"no price difference, using {pm}")
            body = f"{verb} on order {oid}, " + ", ".join(details) + f", {price}"
    if pm:
        method = profile.get("payment_methods", {}).get(pm)
        if method is None and (name != "return_delivered_order_items" or
                               "payment_methods" in profile or paid[0]["payment_method_id"] != pm):
            return None
        if method is not None:
            cert["method"] = method
            if method.get("source") == "gift_card" and charge > 0 and amount(method["balance"]) < charge:
                return None
    for k in cert:
        if k not in source:
            positions = source["intent"] if k in kw or k == "operation" else []
            if k in ("payment", "method", "payment_method_id"):
                positions = positions + source.get("profile", [])
            if k in ("amount", "new_item_ids"):
                positions = positions + source.get("variants", [])
            source[k] = sorted(set(positions + source.get("order_id", [])))
    warning = (" This change can only be made once. Please check that all items are listed."
               if "new_item_ids" in kw else "")
    ask = say(f"I haven't submitted this yet.{warning} May I {body}? "
              "Please reply yes to authorize it, or tell me what to change. "
              "I'll then process it and report the result.")
    t = dict(action=deepcopy(a), ask=ask, index=len(h), source=source,
             scope={k: stamp(v) for k, v in cert.items()})
    if form == "dispatch":
        t["form"] = form
        t["ask"] = say(f"I haven't submitted this yet.{warning} May I {body}? "
                       "Please reply yes to authorize or tell me what to change. "
                       "After your approval I will submit it and send you the result. "
                       "The transaction is still pending until then.")
    if form == "brief":
        t["form"] = form
        t["ask"] = say(f"Awaiting your approval.{warning} Should I {body}? "
                       "Please say yes or tell me what to change.")
    if form=="status":
        t["form"] = form
        t["ask"] = say(f"I haven't submitted this yet. The order is still {order['status']}.{warning}\n"
                       f"1. Approval. May I {body}? Please say yes to authorize or tell me what to change.\n"
                       "2. Store response. Approval alone does not change the order. "
                       "I can submit only after approval. Please check my next message for the result.")
    if form in ("verify", "pending", "revised"):
        # Non-final proposal. Preserve the full payload and any one-shot warning.
        t["form"] = form
        lead = "I haven't submitted this yet."
        if form == "revised":
            lead += " The previous proposal is void. This revision needs a new decision."
        target = {
            "cancel_pending_order": "the cancellation status",
            "return_delivered_order_items": "the return request status",
            "exchange_delivered_order_items": "the exchange request status",
        }.get(name, "the updated order status")
        after = ("I'll check the result here." if form == "pending" else
                 f"I still need to submit the request and check {target} for you.")
        t["ask"] = say(f"{lead}{warning} My proposal is to {body}. {after} "
                       "Do you authorize me to submit this now (yes or no)?")
    return t


def ticket(h, a, form="full"):
    """Issue a proposal, never an authorization. Incomplete evidence fails closed."""
    try:
        return _issue(h, a, form)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, InvalidOperation):
        return None


def disclosure(h, a):
    t = ticket(h, a)
    return t["ask"] if t else None


def diff(t1, t2):
    x, y = (t1 or {}).get("scope", {}), (t2 or {}).get("scope", {})
    return sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))


def valid(h, t):
    """Bind approval to this exact proposal and to the most recent reply."""
    if (not isinstance(t, dict) or len(h) < 2 or t.get("index") != len(h)-2
            or tuple(h[-2]) != ("agent", t.get("ask")) or h[-1][0] != "customer"):
        return False
    reply = h[-1][1]
    if not isinstance(reply, str) or "###STOP###" in reply:
        return False
    if ticket(h[:-2], t.get("action"), t.get("form","full")) != t:
        return False
    if t.get("form","").startswith("proof_"):
        from .choice_consent import detailed
        if detailed(h,t):
            return True
    if t.get("form","").removeprefix("proof_") in ("verb_status","verb_pending","verb_revised","choice_status",
                           "choice_fast","choice_revised","review_offer","review_fast",
                           "review_retry","review_renew","close_offer","close_renew"):
        from .pre_verb import imperative
        if imperative(reply,t["action"]["name"]):
            return True
    return bool(approval(reply) or assent(reply) or
                linked_yes([tuple(x) for x in h], (t["index"], t["ask"], t["action"])))
