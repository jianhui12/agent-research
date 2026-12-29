"""取消、退货的有限表达恢复。仅重建有原始账户证据的待披露草案。"""
import re

from .choice_ground import COURTESY
from .conflict_preference import contains, norm
from .conflict_profile import matched
from .intent_scope import ticket
from .link_location import locate
from .open_space import CANCEL, RETURN, HALT, PM, _method_ids, build_space
from .pre_clauses import _clean, PREFIX


APPRECIATE = re.compile(
    r"\bi would appreciate (?:it )?if "
    r"(?=(?:the |my )?refund (?:could|can|would) (?:please )?"
    r"(?:go|be (?:sent|issued|credited|processed|applied|made|put|returned)) (?:back )?"
    r"(?:to|onto|on) (?:my |the )?(?:original|same|gift card|credit card|paypal|"
    r"credit_card_\w+|gift_card_\w+|paypal_\w+)\b)")
WHOLE = re.compile(r"\bcancel(?:ling|ing)? (?:(?:my|this|the|that|pending|whole|entire|an|a) )*"
                   r"(?:order\b|#?w\d+\b)")
CAUSE = re.compile(r"\b(no longer (?:need|want)|(?:accidentally |mistakenly )?ordered) "
                   r"(?:my|the|these|those) items(?=\s*(?:by (?:mistake|accident)\b|[.!?,;]|$))")
PAY_ID = re.compile(r"\b(?:credit_card|gift_card|paypal)_\w+\b")
WORDS = set("""
    a an the my this that these those it i am would like to for in on from with of be is was
    are have had them please want need can could you help me thanks thank hi hello and
    order number id pending delivered received recently purchase made placed ordered by as
    cancel cancellation cancelling canceling return returning request initiate process
    items item products product whole entire both two all everything following
    because reason due mistake mistakenly accidentally accident longer needed unneeded
    unnecessary no refund issue issued processed sent credited applied returned put back
    go onto original same payment method form use used credit card gift paypal
    actually instead
""".split())


def _clean_turn(t, profile, names, cancel):
    s = _clean(norm(t).replace("i'd ", "i would ").replace("i'm ", "i am "), profile, names)
    if PREFIX.match(s):
        raise ValueError("identity")
    s = COURTESY.sub(" ", APPRECIATE.sub("", s))
    if cancel:
        # 此处仅规范原因中的集合指代，不删除取消操作中的任何商品限制。
        s = CAUSE.sub(r"\1 it", s)
    reason = re.sub(r"\bno longer (?:(?:need|want) (?:it|them|the order|this order)|needed)"
                    r"(?=\s*(?:[.!?,;]|$))", " ", s) if cancel else s
    if HALT.search(s) or re.search(r"[$€£<>]|###|\bno\b", reason):
        raise ValueError("conditional or negative")
    return s


def _narrow(h, prior, oid, space):
    if locate(h) != (None, oid):
        return space
    uid, profile, orders = matched(h)
    if not uid or not profile or oid not in profile["orders"]:
        return space
    order = orders[oid]
    items = order["items"]
    names = sorted((norm(x["name"]) for x in items), key=lambda k: (-len(k), k))
    if not names or len(set(names)) != len(names) or not all(names):
        return space
    cancel = order["status"] == "pending"
    op = CANCEL if cancel else RETURN
    if space.get("operation") not in (None, op) or prior and (
            prior["name"] != op or prior["kwargs"]["order_id"] != oid):
        return space
    view = [(r, _clean_turn(s, profile, names, cancel) if r == "customer" else s) for r,s in h]
    turns = [s for r,s in view if r == "customer"]
    text = " ".join(turns)
    if cancel:
        if not WHOLE.search(text) or re.search(r"\b(?:return\w*|items?|products?)\b", text):
            return space
    elif (not re.search(r"\breturn(?:ing)?\b", text) or re.search(r"\bcancel\w*\b", text)):
        return space
    # 有名单时必须能单独核对每件。多轮重复不自动增补、替换或删去商品。
    named = [x["item_id"] for x in items if contains(text, norm(x["name"]))]
    if cancel and named:
        return space
    if not cancel and not named and not re.search(r"\b(?:all (?:the )?items|whole order|entire order)\b", text):
        return space
    residue = re.sub(r"\bw\d+\b", " ", PAY_ID.sub(" ", text))
    for name in names:
        residue = re.sub(r"(?<!\w)"+re.escape(name)+r"(?!\w)", " ", residue)
    if set(re.findall(r"\b\w+\b", residue)) - WORDS:
        return space
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        return space
    original = paid[0]["payment_method_id"]
    methods = profile["payment_methods"]
    specified = set()
    for t in turns:
        if PM.search(t):
            channels = _method_ids([t], methods, original, op, {})
            if len(channels) != 1:
                return space
            pm, = channels
            if (pm not in methods or (cancel or re.search(r"\b(?:original|same)\b",t)) and pm != original):
                return space
            specified.add(pm)
    if len(specified) > 1:
        return space
    z = build_space(view, prior, resolved=oid)
    if z["operation"] != op or z["oid"] != oid or z["read"]:
        return space
    if len(z["choices"]) != 1:
        if not z["choices"] and z["missing"] in ("reason", "item", "payment"):
            return z
        return space
    a, = z["choices"]
    if a == prior or not ticket(h, a):
        return space
    if cancel:
        cause = (bool(re.search(r"\b(?:mistake|accident|accidentally|mistakenly)\b", text)),
                 bool(re.search(r"\b(?:no longer (?:need|needed|want)|unneeded|unnecessary)\b", text)))
        if sum(cause) != 1:
            return space
    else:
        ids = a["kwargs"]["item_ids"]
        if (named and ids != named or prior and ids != prior["kwargs"]["item_ids"] or
                re.search(r"\b(?:both|two)\b", text) and len(ids) != 2):
            return space
        if not specified:
            return dict(z, missing="payment", choices=[])
        if specified != {a["kwargs"]["payment_method_id"]}:
            return space
    return z


def ground_refund(h, prior, oid, space):
    """不处理商品更换、读取请求或已有候选，不授予任何执行权限。"""
    if (not oid or space.get("oid") not in (None, oid) or space.get("read") or space.get("choices")
            or space.get("operation") not in (None, CANCEL, RETURN)):
        return space
    try:
        return _narrow(h, prior, oid, space)
    except (AttributeError, KeyError, TypeError, IndexError, ValueError, StopIteration):
        return space
