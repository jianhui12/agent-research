"""One question about a distinguishing field. Selection cannot grant permission."""
from copy import deepcopy
import re

from .intent_scope import amount, ticket
from .op_policy import account, lookup, records, say


PROMPT = {
    "order_id": "Which order do you mean?",
    "operation": "What would you like to do?",
    "item_ids": "Which items should I include?",
    "new_item_ids": "Which replacement would you like?",
    "reason": "What is the reason for cancelling?",
    "payment_method_id": "Which payment method should I use?",
}
OPERATIONS = {
    "return_delivered_order_items": "return items",
    "exchange_delivered_order_items": "exchange items",
    "modify_pending_order_items": "change items",
    "modify_pending_order_payment": "change payment",
    "modify_pending_order_address": "change shipping address",
    "cancel_pending_order": "cancel order",
}
ORDINAL = ("first", "second", "third", "fourth", "fifth", "sixth")


def _norm(s):
    return " ".join(s.casefold().split())


def _label(field, a, order, methods, catalogs):
    k = a["kwargs"]
    if field == "operation":
        label = OPERATIONS[a["name"]]
        return label, [label.split()[0]] if label.startswith(("exchange", "return")) else []
    if field == "order_id":
        return k[field], [k[field].lstrip("#")]
    if field == "reason":
        return k[field], []
    if field == "payment_method_id":
        pm = k[field]
        source = methods[pm]["source"].replace("_", " ")
        aliases = [pm, source]
        if len(order.get("payment_history", [])) == 1 and order["payment_history"][0]["payment_method_id"] == pm:
            aliases += ["original payment", "original payment method"]
            if source.endswith("card"):
                aliases.append("original card")
        return f"{source} ({pm})", aliases
    by_id = {x["item_id"]: x for x in order["items"]}
    labels, aliases = [], []
    for i, old in enumerate(k["item_ids"]):
        item, sku = by_id[old], k[field][i]
        row = item if field == "item_ids" else catalogs[item["product_id"]]["variants"][sku]
        attrs = sorted((str(key), str(v)) for key, v in row.get("options", {}).items())
        description = ", ".join(f"{key} {v}" for key, v in attrs)
        labels.append(", ".join(x for x in (item["name"], sku, description, f"USD {amount(row['price']):.2f}") if x))
        if len(k[field]) == 1:
            aliases.extend([sku, item["name"]])
            for key, value in attrs:
                aliases.extend([value, key+" "+value])
    return " + ".join(labels), aliases


def question(h, proposals, read=None):
    """Recheck every proposal on this prefix. No question if one field cannot separate all options."""
    if not 2 <= len(proposals) <= 6 or not all(ticket(h, a) for a in proposals):
        return
    if read is None:
        uid, _, orders = lookup(h)
        profile = account(h)
    else:
        uid, profile, orders = read(h)
    if not uid or profile.get("user_id") != uid:
        return
    methods = profile.get("payment_methods", {})
    for a in proposals:
        k = a["kwargs"]
        oid = k.get("order_id")
        if (oid not in profile.get("orders", []) or orders.get(oid, {}).get("user_id") != uid
                or ("payment_method_id" in k and k["payment_method_id"] not in methods)):
            return
    catalogs = {r["product_id"]: r for req, r in records(h)
                if req["name"] == "get_product_details" and isinstance(r, dict)
                and r.get("product_id") and r["product_id"] == req["kwargs"].get("product_id")}
    for field in PROMPT:
        values = [a["name"] if field == "operation" else a["kwargs"].get(field) for a in proposals]
        if field == "item_ids":
            values = [sorted(v) if v else v for v in values]
        if all(v == values[0] for v in values):
            continue
        # Never infer a higher-level decision (order, operation) from a lower-level option.
        if any(v is None for v in values) or not all(values.count(v) == 1 for v in values):
            if field in ("order_id", "operation", "item_ids"):
                return
            continue
        choices = []
        for a in proposals:
            try:
                label, aliases = _label(field, a, orders[a["kwargs"]["order_id"]], methods, catalogs)
            except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
                return
            if re.search(r"[\r\n]|###STOP###", label):
                return
            choices.append(dict(action=deepcopy(a), label=label,
                                aliases=sorted({_norm(s) for s in [label]+aliases if s.strip()})))
        if len({_norm(c["label"]) for c in choices}) != len(choices):
            return
        options = " ".join(f"({i}) {c['label']}" for i, c in enumerate(choices, 1))
        if len(options) > 760:
            return
        prompt = PROMPT[field]+" "+options+" Please choose one number or describe a different preference."
        return dict(field=field, ask=say(prompt), choices=choices)


def select(q, reply):
    """Only a unique full reply can select a draft. The caller must issue a fresh complete ticket."""
    if not q or not isinstance(reply, str):
        return
    text = _norm(reply).replace("’", "'").rstrip("!. ")
    if (not text or "###" in text or "?" in text or re.search(
            r"\b(?:yes|yep|yeah|sure|ok|okay|stop|wait|never mind|nevermind|withdraw|neither|"
            r"both|and|or|but|if|unless|not|except|don't|instead|no(?! longer needed\b))\b", text)):
        return
    text = re.sub(r",? please$", "", text)
    text = re.sub(r"^(?:please )?(?:(?:i (?:choose|want|prefer)|i'd like|i'll take|use|go with) )?", "", text)
    operation = q["choices"][0]["action"]["name"].split("_")[0]
    if q["field"] == "payment_method_id" and operation == "return":
        text = re.sub(r"^refund (?:it )?to ", "", text)
    if q["field"] == "item_ids" and operation in ("return", "exchange"):
        text = re.sub("^"+operation+" ", "", text)
    text = re.sub(r"^(?:my|the) ", "", text)
    if text in ("cancel", "stop", "proceed", "go ahead", ""):
        return
    matches = []
    for i, c in enumerate(q["choices"], 1):
        ordinal = ORDINAL[i-1]
        if (re.fullmatch(rf"(?:(?:option|number|choice) )?#?{i}", text)
                or text in (ordinal, ordinal+" one", ordinal+" option")
                or text in c["aliases"] or text.removesuffix(" one") in c["aliases"]):
            matches.append(c["action"])
    if len(matches) == 1:
        return deepcopy(matches[0])
