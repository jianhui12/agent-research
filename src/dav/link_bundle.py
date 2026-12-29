"""同一订单的商品变更。按公开订单状态分流，偏好归一化不改写交易证据。"""
from itertools import product
from math import prod
import re

from .conflict_preference import norm
from .conflict_profile import matched
from .intent_scope import ticket
from .link_semantic import bind_parts, boolean_text, _dictionary, _parts
from .open_facets import solve, STOP
from .open_intake import EMAIL
from .open_joint import MIXED
from .open_space import CHANGE, EXCHANGE, _method_ids
from .op_policy import WRITES, action, records


FORGOT = re.compile(
    r"\b(?:i (?:do not|don't|dont) (?:know|recall|have|remember)|"
    r"i (?:can't|cannot) (?:remember|recall|find)|i forgot|i'm not sure (?:of|about)) "
    r"(?:(?:my|the|that|its|this|exact) )*(?:order (?:id|number|no\.?)|order #)"
    r"(?: (?:right now|offhand|with me|at hand|on hand))?(?!\w)")
ACCOUNT = re.compile(
    r"\b(?:(?:my |the )?(?:first |last |full )?name (?:is|:)|i am|i'm) "
    r"[a-z'’-]+(?: [a-z'’-]+)?(?=\s*(?:[,!.;]|$| and | zip | postal ))")
POSTAL = re.compile(r"\b(?:my |the )?(?:zip(?: code)?|postal code)\s*(?:is|:|=)?\s*\d{5}\b")
OP_EXCHANGE = re.compile(r"\b(?:exchanges?|exchanging|swaps?|swapping)\b")
OP_ITEM = re.compile(r"\b(?:modif(?:y|ied|ying|ications?)|changes?|changing|changed|"
                     r"updates?|updating|switch|replace(?:ment)?s?|replacing)\b")
OTHER = re.compile(r"\b(?:returns?|returning|cancels?|cancell?ing|cancellation|"
                   r"address|delivery location|recipient|change (?:the |my )?shipping)\b")
METHOD = re.compile(
    r"\b(?:modify|update|change|switch|replace|make changes to) (?:the |my |an? )?"
    r"(?:order's |order )?(?:payment(?: method)?|credit card|billing details|card)\b")
DENY = re.compile(r"\b(?:no thanks|no thank you|never mind|nevermind|forget it|hold on|"
                  r"back out|do not|stop|withdraw|not yet|leave it|don't|dont)\b")
MANY = re.compile(r"\b(?:both|two items|couple of (?:my )?(?:items|products)|"
                  r"another item|other items|multiple items|several items)\b")


def _turns(h):
    """只删除明确身份元数据和忘记订单号的子句，剩余拒绝和价格条件仍参与判定。"""
    for i,(role,text) in enumerate(h):
        if role!="customer":
            continue
        q = h[i-1][1].get("kwargs",{}).get("content","") if i and h[i-1][0]=="agent" else ""
        s = FORGOT.sub(" ",EMAIL.sub(" ",norm(text)))
        s = re.sub(r"\b(?:(?:my|the) )?e-?mail(?: address)?\s*(?:is|:)\s*(?=[,.!;]|$|and\b)"," ",s)
        if (re.search(r"\b(?:e-?mail|zip|postal code|last name)\b",q,re.I) and
                not (STOP.search(s) or MIXED.search(s) or DENY.search(s) or
                     re.search(r"\b(?:no|not|instead|actually|yes)\b",s))):
            if re.fullmatch(r"(?:[a-z'’-]+\s+[a-z'’-]+[, ]*)?\d{5}[.!]?",s.strip()):
                continue
            if not (OP_ITEM.search(s) or OP_EXCHANGE.search(s)):
                s = ACCOUNT.sub(" ",s)
            s = POSTAL.sub(" ",s)
        s = re.sub(r"#?\bw\d+\b"," ",s)
        s = " ".join(s.split()).strip(" ,.:;!")
        if s and s not in {"and","my order","the order","order","order number","order id"}:
            yield q,s


def _surface(text):
    """把复数、操作引导和口语衔接词转成 v39 可理解的形式。"""
    text = OP_EXCHANGE.sub("exchange",text)
    text = OP_ITEM.sub("change",text)
    text = re.sub(r"\b(?:the following|as follows|here are|specifically|in particular)\b"," ",text)
    text = re.sub(r"\b(?:in|on|from|to|for) (?:(?:the|a|my|this|that|an|pending|delivered) )*"
                  r"order\b"," ",text)
    text = re.sub(r"\b(?:my|the|this) order\b"," ",text)
    text = re.sub(r"\b(?:the )?(?:first|second)ly\b"," ",text)
    text = re.sub(r"\b(?:which|that's|it’s|it's)\b","it is",text)
    text = re.sub(r"\b(?:i'm looking to|i was hoping to|i want to|i would like to|"
                  r"i'd like to|i need to|could you please)\b"," ",text)
    return " ".join(text.split()).strip(" ,.:;!")


def _preferences(turns,items):
    refs = _dictionary(items)
    for q,text in turns:
        s = _surface(text)
        if not s:
            continue
        # 去除首个名称前的订单引导，不丢掉颜色、尺寸或未知约束。
        names = _parts(s,refs,[])
        if names and re.fullmatch(
                r"(?:(?:make|a|an|couple|of|some|few|changes?|exchange|my|the|"
                r"items?|products?|and|two|both|please|these|to|for|need|want|are|they)\b|[\s,.:;])*",
                s[:names[0][0]]):
            s = s[names[0][0]:]
        yield q,s


def _kind(texts,items,status,prior):
    if prior and prior["name"] in (EXCHANGE,CHANGE):
        return prior["name"]
    if any(OP_EXCHANGE.search(s) for s in texts):
        return EXCHANGE
    # 单纯改付款、地址或取消仍交原流程处理，不能以通用“修改”推导商品。
    residual = [METHOD.sub("",s) for s in texts]
    if not any(OP_ITEM.search(s) for s in residual):
        return
    if any(OTHER.search(s) or METHOD.search(s) for s in texts):
        refs = _dictionary(items)
        if not any(_parts(s,refs,[]) or re.search(r"\b(?:items?|products?)\b",s) for s in residual):
            return
    return EXCHANGE if status=="delivered" and any(
        re.search(r"\breplac(?:e|ing|ement)\b",s) for s in residual) else CHANGE


def _joint(h,prior,oid):
    uid,profile,orders = matched(h)
    out = dict(oid=oid,operation=None,choices=[],read=None,focus=None,missing="order")
    if not uid or not profile or oid not in orders or oid not in profile["orders"]:
        return out
    order = orders[oid]
    items,status = order["items"],order["status"]
    turns = list(_turns(h))
    texts = [s for q,s in turns]
    op = _kind(texts,items,status,prior)
    if not op:
        return
    out.update(operation=op,missing="item")
    old = (prior or {}).get("kwargs",{})
    mentioned = {"#"+v.upper() for r,s in h if r=="customer" for v in re.findall(r"\bW\d+\b",s,re.I)}
    if (not texts or (mentioned and mentioned!={oid}) or old.get("order_id",oid)!=oid or
            (prior and (prior["name"]!=op or not old)) or
            any(r=="agent" and a["name"] in WRITES for r,a in h) or
            any(MIXED.search(s) or STOP.search(s) or DENY.search(s) or OTHER.search(s) or
                METHOD.search(s) or s in {"no","nope"} for s in texts)):
        return dict(out,missing="other",blocked=True)
    if (status!=("delivered" if op==EXCHANGE else "pending") or
            (op==CHANGE and any(OP_EXCHANGE.search(s) for s in texts))):
        return dict(out,missing="operation")
    try:
        rows = bind_parts(list(_preferences(turns,items)),items)
    except ValueError:
        return out
    ids = [x["item_id"] for x,_ in rows]
    if (not 1<=len(rows)<=3 or len(set(ids))!=len(rows) or
            len({x["product_id"] for x,_ in rows})!=len(rows) or
            (len(rows)==1 and any(MANY.search(s) for s in texts)) or
            (len(rows)<3 and any(re.search(r"\bthree (?:items|products)\b",s) for s in texts))):
        return out
    if old and old.get("item_ids")!=ids:
        return dict(out,blocked=True)
    known = list(records(h))
    sets = []
    for x,pieces in rows:
        req = action("get_product_details",product_id=x["product_id"])
        seen = [y for a,y in known if a==req]
        if not seen:
            return dict(out,read=req,missing="variant")
        cat = seen[-1]
        if not isinstance(cat,dict) or cat.get("product_id")!=x["product_id"] or not cat.get("variants"):
            return dict(out,missing="variant",blocked=True)
        variants = cat["variants"]
        sets.append(solve(x,variants,[boolean_text(s,variants) for s in pieces]))
    if any(z["blocked"] for z in sets):
        return dict(out,missing="other",blocked=True)
    unresolved = [i for i,z in enumerate(sets) if len(z["ids"])!=1]
    if unresolved:
        j=min(unresolved,key=lambda i:len(sets[i]["ids"]))
        x=rows[j][0]
        out.update(missing="variant",focus=(x["name"],sets[j]["missing"] or list(x["options"])))
        if not sets[j]["ids"] or prod(len(z["ids"]) for z in sets)>6:
            return out
    paid = order["payment_history"]
    if len(paid)!=1 or paid[0]["transaction_type"]!="payment":
        return dict(out,missing="payment",blocked=True)
    methods = _method_ids(texts,profile["payment_methods"],paid[0]["payment_method_id"],op,old)
    if len(methods)!=1:
        return dict(out,missing="payment")
    for combo in product(*(z["ids"] for z in sets)):
        a = action(op,order_id=oid,item_ids=ids,new_item_ids=list(combo),payment_method_id=methods[0])
        if ticket(h,a):
            out["choices"].append(a)
    if not unresolved:
        out["missing"] = None if out["choices"] else "payment"
    return out


def bundle(h,prior,oid):
    """外部先定位唯一订单。此处再次查验账户归属与各商品证据，不继承授权。"""
    try:
        return _joint(h,prior,oid)
    except (TypeError,KeyError,AttributeError,IndexError,ValueError,StopIteration):
        return dict(oid=oid,operation=None,choices=[],read=None,focus=None,missing="other",blocked=True)
