"""Rebuild proposals from authenticated public history. This module never issues consent."""
import re
from .conflict_ground import _methods
from .conflict_preference import norm, contains, parse_attributes
from .conflict_profile import matched
from .intent_scope import ticket
from .open_intake import target
from .op_policy import account, action, lookup, records, WRITES


CANCEL = "cancel_pending_order"
RETURN = "return_delivered_order_items"
EXCHANGE = "exchange_delivered_order_items"
CHANGE = "modify_pending_order_items"
PAY = "modify_pending_order_payment"
HALT = re.compile(r"###stop###|n't\b|\b(wait|stop|do not|not|neither|except|unless|withdraw|"
                  r"never mind|forget it|no thanks|hold off|without|if|another order|other order|pause|"
                  r"ship(?:ping)? (?:it )?to|address|deliver(?:y)? to|recipient|send (?:it )?to my office|"
                  r"cheaper|cheapest|lowest|under|less than|at most|before|rather than|instead of)\b")
PM = re.compile(r"\b(?:credit_card_\w+|gift_card_\w+|paypal_\w+|gift ?card|cards?|payment|"
                r"ending|last four|paypal|visa|mastercard|amex|original method|wallet|bank|"
                r"cash|venmo|voucher|debit)\b")


def _operation(turns, previous):
    op = previous
    for text in turns:
        kinds = {k for k,p in ((RETURN,r"return(?:ing)?"),(CANCEL,r"cancel(?:lation|ling)?"),
                               (EXCHANGE,r"exchange|swap|replace|exchanging"))
                 if re.search(r"\b(?:"+p+r")\b",text)}
        if len(kinds)>1:
            op = None
        elif kinds:
            op = kinds.pop()
        elif op is None:
            if re.search(r"\b(change|switch|modify|update)\b",text):
                op = PAY if re.search(r"\b(change|switch|modify|update) (?:my |the )?"
                                      r"(?:payment|credit card|card)\b",text) else CHANGE
            elif re.search(r"\brefund\b",text):
                op = RETURN
    return op


def _item(turns, items, op, previous):
    for text in reversed(turns):
        ids = {x["item_id"] for x in items if contains(text,x["item_id"])}
        named = [x for x in items if contains(text,norm(x["name"]))]
        if re.search(r"\b(?:all (?:the )?items|everything|entire order|whole order)\b",text):
            return items if op == RETURN and not (ids or named) else []
        if ids:
            if named and not ids <= {x["item_id"] for x in named}:
                return []
            named = [x for x in items if x["item_id"] in ids]
        if named:
            if len(named)==1 and not re.search(r"\b(also|both|another item)\b",text):
                return named
            if (op == RETURN and len(named)==len({x["item_id"] for x in named})
                    and re.search(r"\b(both|and)\b",text)):
                return named
            return []
        if (re.search(r"\b(other item|different item|another item|item (?:id|number))\b",text)
                or (contains(text,"also") and not PM.search(text))):
            return []
    old = [x for x in items if x["item_id"] in previous.get("item_ids",[])]
    return old if len(old)==1 else (items if len(items)==1 else [])


def _method_ids(turns, methods, original, op, previous):
    for text in reversed(turns):
        if re.fullmatch(r"(?:the |my )?(?:original|same one|same method)[.! ]*",text):
            return [original] if op != PAY else []
        if not PM.search(text):
            continue
        if re.search(r"\b(different|another|change|switch|other) (?:my |the )?(?:payment|card)",text):
            if not re.search(r"\b(?:\w+_card_\w+|paypal(?:_\w+)?|gift card|credit card|ending|last four)\b",text):
                return []
        methods_found = _methods(text,methods,original,op==RETURN)
        if op == PAY:
            methods_found = [m for m in methods_found if m!=original]
        return methods_found
    old = previous.get("payment_method_id")
    if old and old in methods and any(contains(t,old) for t in turns):
        return [old]
    # The original payment may be *proposed* and must be disclosed. Never pick a new debit account.
    return [original] if op!=PAY and original in methods else []


def _replacements(turns, item, variants, revising):
    """最新明确属性逐字段覆盖，未变的规格保留原商品值。"""
    base = {k:norm(v) for k,v in item["options"].items()}
    wanted, free, code = {}, set(), None
    unresolved = False
    for i,text in enumerate(turns):
        if re.search(r"\b(or|either)\b",text):
            unresolved = True
            continue
        # Ignore old colour/size before the directional phrase when the target supplies attributes.
        for tail in reversed(re.split(r"\b(?:for|to|into)\b",text)[1:]):
            if parse_attributes(tail,variants):
                text = tail
                break
        skus = {s for s in variants if s!=item["item_id"] and contains(text,norm(s))}
        if len(skus)>1 or (re.search(r"\bsku\b",text) and not skus):
            unresolved = True
            continue
        attrs = parse_attributes(text,variants)
        if attrs is None:
            unresolved = True
            continue
        if attrs or skus:
            unresolved = False
        elif (i and (not PM.search(text) or re.search(r"\b(?:make that|colou?r|size|sku)\b",text)) and
              (re.search(r"\b(actually|instead|change|make that|rather|different|another)\b",text)
               or (revising and i==len(turns)-1))):
            unresolved = True
        if skus:
            code = skus.pop()
            wanted = {k:norm(v) for k,v in variants[code]["options"].items()}
            if any(wanted.get(k)!=v for k,v in attrs.items()):
                return []
        elif attrs:
            code = None
        for k in base:
            if re.search(r"\bany\s+"+re.escape(norm(k))+r"\b",text):
                free.add(k)
                wanted.pop(k,None)
        wanted.update(attrs)
        free.difference_update(attrs)
    if unresolved or (not code and not any(base.get(k)!=v for k,v in wanted.items())):
        return []
    constraints = {k:v for k,v in base.items() if k not in free}
    constraints.update(wanted)
    return sorted(s for s,row in variants.items() if s!=item["item_id"] and
                  (code is None or code==s) and row.get("available") is True and set(row["options"])==set(base) and
                  all(norm(row["options"].get(k,""))==v for k,v in constraints.items()))


def _space(h,prior,resolved=None,metadata=None):
    uid,_,orders = lookup(h)
    old = (prior or {}).get("kwargs",{})
    turns = [norm(t) for r,t in h if r=="customer"]
    if metadata is not None:
        turns = [metadata.sub(" ",t) for t in turns]
    out = dict(read=None,choices=[],missing="other",operation=None,oid=None)

    def missing(field, read=None):
        return dict(out,missing=field,read=read)

    if (not turns or any(HALT.search(t) for t in turns) or re.fullmatch(
            r"(?:no|nope|cancel|nevermind)[.! ]*",turns[-1]) or
            any(r=="agent" and a["name"] in WRITES for r,a in h)):
        return out
    if prior and (re.fullmatch(r"(yes|ok|okay|sure|no thanks|no thank you)[.! ]*",turns[-1])
                  or not any(re.search(r"\b(?:return\w*|cancel\w*|exchange\w*|swap|replace|"
                                       r"change|modify|switch|update|refund)\b",t) for t in turns)):
        return out
    op = _operation(turns,(prior or {}).get("name"))
    out["operation"]=op
    seen = [a for a,_ in records(h)]
    if not uid:
        return missing("order")
    data = account(h)
    if not data:
        read = action("get_user_details",user_id=uid)
        return missing("order",read if read not in seen else None)
    allowed = set(data.get("orders",[]))
    ids = {"#"+n.upper() for t in turns for n in re.findall(r"\b(w\d+)\b",t)}
    inferred = resolved or target(h)
    ids = ids or ({inferred} if inferred else allowed)
    if len(ids)!=1 or not ids<=allowed:
        return missing("order")
    oid = out["oid"] = ids.pop()
    if old.get("order_id",oid)!=oid:
        return missing("order")
    if oid not in orders:
        read = action("get_order_details",order_id=oid)
        return missing("order",read if read not in seen else None)
    _,profile,orders = matched(h)
    if not profile:
        return out
    order = orders[oid]
    if op not in {CANCEL,RETURN,CHANGE,EXCHANGE,PAY}:
        return missing("operation")
    if order.get("status")!=("delivered" if op in (RETURN,EXCHANGE) else "pending"):
        return missing("operation")

    def finish(candidates, field):
        choices = [a for a in candidates if ticket(h,a)]
        if not choices or len(choices)>6:
            return missing(field)
        return dict(out,choices=choices,missing=None if len(choices)==1 else field)

    if op==CANCEL:
        if any(re.search(r"\b(?:partial|item|items|just the|only the)\b",t)
               or any(contains(t,norm(x["name"])) for x in order["items"]) for t in turns):
            return missing("operation")
        for text in reversed(turns):
            reasons = [r for r,p in (("ordered by mistake",r"\b(?:mistake|accident|accidentally|mistakenly)\b"),
                       ("no longer needed",r"\b(?:no longer (?:need|needed|want)|unneeded|unnecessary)\b"))
                       if re.search(p,text)]
            if reasons:
                return finish([action(op,order_id=oid,reason=v) for v in reasons],"reason")
        return missing("reason")
    paid = order["payment_history"]
    if len(paid)!=1 or paid[0]["transaction_type"]!="payment":
        return missing("payment")
    pm = _method_ids(turns,profile.get("payment_methods",{}),paid[0]["payment_method_id"],op,old)
    if op==PAY:
        return finish([action(op,order_id=oid,payment_method_id=m) for m in pm],"payment")
    items = _item(turns,order["items"],op,old)
    if not items:
        return missing("item")
    args = dict(order_id=oid,item_ids=[x["item_id"] for x in items])
    if op==RETURN:
        return finish([action(op,**args,payment_method_id=m) for m in pm],"payment")
    item = items[0]
    read = action("get_product_details",product_id=item["product_id"])
    catalog = next((r for a,r in reversed(list(records(h))) if a==read),None)
    if not isinstance(catalog,dict) or catalog.get("product_id")!=item["product_id"]:
        return missing("variant",read if read not in seen else None)
    skus = _replacements(turns,item,catalog["variants"],bool(old))
    if not skus or len(skus)>6 or (len(skus)>1 and not pm):
        return missing("variant")
    if len(pm)!=1:
        return missing("payment" if len(skus)==1 else "variant")
    choices = [action(op,**args,new_item_ids=[s],payment_method_id=pm[0]) for s in skus]
    return finish(choices,"variant" if len(skus)>1 else "payment")


def build_space(h, prior=None, *, resolved=None, metadata=None):
    """Build proposals only. A prior action supplies context, never approval."""
    try:
        return _space(h,prior,resolved,metadata)
    except (TypeError,ValueError,KeyError,AttributeError,IndexError,StopIteration):
        return dict(read=None,choices=[],missing="other",operation=None,oid=None)
