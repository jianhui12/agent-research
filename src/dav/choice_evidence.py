"""逐段完整覆盖首次请求。一个片段无法归类，就不引入新交易。"""
import re

from .conflict_preference import norm
from .conflict_profile import matched
from .intent_scope import ticket
from .link_location import locate
from .open_space import CANCEL, RETURN
from .op_policy import action


DEMAND = r"(?:(?:i (?:would like|need|want) to|(?:can|could) you(?: please)?|please) )?"
ORIGINAL = r"(?:the |my )?original (?:payment method|form of payment|method of payment)"
REFUND = (
    r"(?:for (?:a |the )?refund|(?:i would like |please )?(?:a |my |the )?refund"
    r"(?: to (?:go|be (?:sent|issued|credited|processed)))?|"
    r"i would appreciate (?:it )?if (?:(?:it|they|the items) (?:could|would) be refunded|"
    r"(?:the |my )?refund (?:could|would) (?:go|be (?:sent|issued|processed|credited))))"
    r" (?:back )?(?:to|on|onto) "+ORIGINAL)
MISTAKE = (
    r"(?:(?:because|since|as) )?(?:(?:the |my |this |that )?order was (?:placed|made)|"
    r"it was (?:placed|made|ordered)|i (?:placed|made) (?:the|this|that|my) order|"
    r"i ordered (?:it|them|the items)) by (?:mistake|accident)")
UNNEEDED = (
    r"(?:(?:because|since|as) )?(?:i no longer (?:need|want) (?:it|them|"
    r"(?:the|my|this|that) order|(?:the|these|those) items(?: (?:from|in) (?:this|that|the) order)?)"
    r"|(?:it|the order) is no longer needed)")
CONTACT = (r"(?:please )?let me know if you need (?:any )?(?:additional |more |further )?"
           r"(?:info(?:rmation)?|details)(?: from me)?")
SERVICE = (r"(?:(?:can|could) you (?:please )?(?:assist|help) me (?:with|in) (?:this|that)"
           r"|thanks(?: in advance)?|thank you(?: (?:very much|for your (?:help|assistance)))?"
           r"|hello(?: there)?|hi(?: there)?|hey|good (?:morning|afternoon|evening))")


def _rules(profile, order):
    """对当前账户实例化词法表。身份信息和商品名不允许任意通配。"""
    rules = [("social", SERVICE), ("social", CONTACT)]
    person = profile.get("name") or {}
    full = " ".join(norm(person.get(k) or "") for k in ("first_name","last_name"))
    email = norm(profile.get("email") or "")
    zip_code = norm((profile.get("address") or {}).get("zip") or "")
    if full == full.strip() and full:
        rules.append(("name", r"(?:i am|my (?:full )?name is|this is) "+re.escape(full)))
    if email:
        rules.append(("email", r"(?:(?:my )?e-?mail(?: address)?(?: is|:)? )?"+re.escape(email)))
    if re.fullmatch(r"\d{5}", zip_code):
        rules.append(("zip", r"(?:(?:my )?(?:zip(?: code)?|postal code)(?: is|:)? )?"+zip_code))
    code = r"#?"+re.escape(order["order_id"].lower().removeprefix("#"))
    number = r"(?:order (?:number |id )?)?"+code
    rules += [("order", r"(?:(?:my |the )?order (?:number |id )?(?:is |: )?)?"+code),
              ("channel", REFUND), ("channel", ORIGINAL)]
    if order["status"] == "pending":
        rules += [
            ("cancel", r"i have (?:an?|the) (?:pending )?order "+code+
             r" (?:that |which )?i (?:would like|want|need) to cancel(?: in full)?"),
            ("cancel", DEMAND+r"cancel (?:(?:(?:my|the|this|that|an) )?"
             r"(?:(?:entire|whole|pending) )?order(?: (?:number |id )?"+code+r")?|"+code+r")(?: in full)?"),
            ("mistake", MISTAKE), ("unneeded", UNNEEDED)]
    elif order["status"] == "delivered":
        terms = sorted((norm(x["name"]) for x in order["items"]), key=lambda t: (-len(t), t))
        if not terms or not all(terms) or len(terms) != len(set(terms)):
            raise ValueError("non-unique item names")
        name = "(?:"+"|".join(map(re.escape, terms))+")"
        rules.append(("return", DEMAND+r"(?:return|request a return (?:for|of)) "
                      r"(?P<both>both )?(?:the |my )?(?P<first>"+name+r")"
                      r"(?:,? and (?:the |my )?(?P<second>"+name+r"))?"
                      r"(?: (?:from|in|on) (?:my |the )?"+number+r")?"))
    return [(tag, re.compile(pattern+r"(?=$|[\s,.!?;])")) for tag, pattern in rules]


def _read(h, rules):
    events = set()
    selections = set()
    for r, text in h:
        if r != "customer":
            continue
        s = norm(text).replace("i'd ", "i would ").replace("i'm ", "i am ")
        if not s:
            raise ValueError("empty turn")
        while s:
            for tag, pattern in rules:
                m = pattern.match(s)
                if m:
                    break
            else:
                raise ValueError("unparsed clause")
            if tag == "return":
                a, b = m["first"], m["second"]
                if a == b or m["both"] and not b:
                    raise ValueError("invalid list")
                selections.add(frozenset([a, b] if b else [a]))
            events.add(tag)
            s = s[m.end():].lstrip(" ,.!?;")
            if s.startswith("and "):
                s = s[4:]
    return events, selections


def _candidate(h, oid):
    if locate(h) != (None, oid):
        return
    uid, profile, orders = matched(h)
    if not uid or not profile or oid not in profile["orders"]:
        return
    order = orders[oid]
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        return
    channel = paid[0]["payment_method_id"]
    if channel not in profile["payment_methods"]:
        return
    events, selections = _read(h, _rules(profile, order))
    causes = events & {"mistake", "unneeded"}
    if "cancel" in events and len(causes) == 1:
        reason = "ordered by mistake" if "mistake" in causes else "no longer needed"
        return action(CANCEL, order_id=oid, reason=reason)
    if "return" in events and "channel" in events and len(selections) == 1:
        names, = selections
        ids = [x["item_id"] for x in order["items"] if norm(x["name"]) in names]
        if len(names) == len(ids) == len(set(ids)):
            return action(RETURN, order_id=oid, item_ids=ids, payment_method_id=channel)


def recover(h, prior, oid, space):
    """只在完整初始交易可证时补回一个待披露方案。复核和授权仍用原始历史。"""
    if (prior is not None or not oid or space.get("oid") not in (None, oid) or space.get("read")
            or space.get("choices") or space.get("operation") not in (None, CANCEL, RETURN)):
        return space
    try:
        a = _candidate(h, oid)
        if a and space.get("operation") in (None, a["name"]) and ticket(h, a):
            return dict(oid=oid, operation=a["name"], choices=[a], read=None, missing=None)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, StopIteration):
        pass
    return space
