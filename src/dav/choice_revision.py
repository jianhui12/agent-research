"""只更新披露候选。相同方案的再次询问和参数变化的重新授权分离。"""
from copy import deepcopy
import re
from .intent_guard import adjacent, withdrawal
from .intent_scope import diff, ticket, valid
from .open_space import CANCEL, CHANGE, EXCHANGE, RETURN
from .op_policy import lookup, records, WRITES


def reask(h, old, a):
    """窄白名单只给重新征询的资格。任何批准仍需下一条完整回答。"""
    if (not adjacent(h,old) or a!=old["action"] or valid(h,old) or
            withdrawal(h[-1][1]) or any(x["name"] in WRITES for x,_ in records(h))):
        return False
    current=ticket(h,a,"review_retry")
    if not current or set(diff(old,current))-{"intent"}:
        return False
    s=" ".join(h[-1][1].lower().replace("’","'").split())
    if re.fullmatch(r"(?:ok(?:ay)?|sure|i agree|confirmed|sounds good|please proceed|"
                    r"yes[,! ]+i (?:agree|confirm|approve))(?:[, ]+thank you)?[.!]?",s):
        return True
    op=a["name"]
    oid=re.escape(a["kwargs"]["order_id"].lower().lstrip("#"))
    verbs={CANCEL:r"cancel",RETURN:r"(?:process|submit) (?:my|the) return for",
           CHANGE:r"(?:change|modify)",EXCHANGE:r"(?:process|submit) (?:my|the) exchange for"}
    if op not in verbs:
        return False
    if re.fullmatch(r"yes[,! ]+(?:please )?(?:go ahead and )?"+verbs[op]+
                    r" (?:my |the )?order #?"+oid+r"[.!]?",s):
        return True
    if op!=CANCEL:
        return False
    proposal=old["ask"]["kwargs"]["content"].lower()
    amount=re.findall(r"\busd [0-9]+\.[0-9]{2} to [a-z0-9_]+\b",proposal)
    if len(amount)!=1:
        return False
    reason=a["kwargs"]["reason"]
    cause=(r"(?:placed by mistake|ordered by mistake)" if reason=="ordered by mistake"
           else r"no longer needed")
    pattern=(r"yes[,! ]+(?:please |i would like to |i'd like to )?cancel order #?"+oid+
             r"(?: \("+cause+r"\))? and (?:request|receive) a refund of "+re.escape(amount[0])+
             r"[.]?(?: please (?:approve|proceed with) the cancellation[.]?)?")
    return bool(re.fullmatch(pattern,s))


def _tokens(text):
    # 保留数字和单位标点，禁止跨短句丢弃条件。不接受仅有子串的匹配。
    return " ".join(text.casefold().replace("’","'").replace('"',"").strip(" .!,").split())


def _amend(h,old):
    a=old["action"]
    op,kw=a["name"],a["kwargs"]
    if op not in (RETURN,CHANGE,EXCHANGE):
        return []
    s=_tokens(h[-1][1])
    order=lookup(h)[2][kw["order_id"]]
    by_id={x["item_id"]:x for x in order["items"]}
    if len(by_id)!=len(order["items"]):
        return []
    items=[by_id[i] for i in kw["item_ids"]]
    if len({_tokens(x["name"]) for x in by_id.values()})!=len(by_id):
        return []
    candidates=[]
    start=r"(?:(?:actually|correction|instead)[, ]+)?(?:please |i want to |i would like to |i'd like to )?"
    for j,x in enumerate(items):
        name=re.escape(_tokens(x["name"]))
        if op==RETURN:
            if len(items)>1 and re.fullmatch(
                r"(?:actually[, ]+)?(?:i only want to return|please (?:only return|return only)|"
                r"i would like to return only|only return) (?:the )?"+name,s):
                b=deepcopy(a)
                b["kwargs"]["item_ids"]=[x["item_id"]]
                candidates.append(b)
            continue
        pid=x["product_id"]
        cat=[v for q,v in records(h) if q["name"]=="get_product_details"
             and q["kwargs"]["product_id"]==pid][-1]
        if cat["product_id"]!=pid:
            return []
        choices=cat["variants"]
        current=choices[kw["new_item_ids"][j]]["options"]
        for sku,row in choices.items():
            opts=row["options"]
            if (row.get("available") is not True or sku==x["item_id"]
                    or set(opts)!=set(current)):
                continue
            changed=[k for k in opts if _tokens(opts[k])!=_tokens(current[k])]
            if len(changed)!=1:
                continue
            k,=changed
            attribute,new,previous=map(lambda t:re.escape(_tokens(t)),(k,opts[k],current[k]))
            subject=(r"(?:change|switch|set) (?:the )?(?:"+attribute+r" (?:of|on|for) (?:the )?"+
                     name+"|"+name+" "+attribute+") to (?:be )?")
            keep=r"(?:[.,] (?:everything else|the rest) (?:remains|stays|should stay|is) (?:the same|unchanged))?"
            if re.fullmatch(start+subject+new+r"(?: instead of "+previous+")?"+keep,s):
                b=deepcopy(a)
                b["kwargs"]["new_item_ids"][j]=sku
                candidates.append(b)
    return candidates


def amend(h,old):
    """相邻回复明确缩小退货范围，或点名某件、某字段且仅有一个可替代规格。"""
    if (not adjacent(h,old) or withdrawal(h[-1][1]) or valid(h,old) or
            any(x["name"] in WRITES for x,_ in records(h))):
        return None
    try:
        candidates=_amend(h,old)
        if len(candidates)!=1:
            return None
        b=candidates[0]
        if b!=old["action"] and ticket(h,b,"review_renew"):
            return b
    except (KeyError,ValueError,AttributeError,TypeError,IndexError):
        return None
