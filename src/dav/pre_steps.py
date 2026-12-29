"""整单与原因分别取证。任何改写只发生于解析视图。"""
import re

from .intent_scope import ticket
from .link_location import ASK_ITEMS, ASK_ONE, ASK_ORDER, CANCEL as intent_cancel, ID
from .open_space import CANCEL, CHANGE, EXCHANGE, build_space
from .op_policy import lookup, say
from .pre_policy import Pre, choose


def reason(h, prior, oid, space):
    if (prior or not oid or space.get("blocked") or space["read"] or space["choices"] or
            space["operation"]!=CANCEL or space.get("oid")!=oid or space["missing"]!="operation"):
        return space
    order = lookup(h)[2].get(oid,{})
    if len(order.get("items",[]))!=1 or order.get("status")!="pending":
        return space
    if not any(r=="customer" and re.search(
            r"\bcancel (?:my |an? |the |this |that )?(?:pending )?order\b",s,re.I) for r,s in h):
        return space
    view=list(h)
    for i,(role,text) in enumerate(h):
        if (role=="customer" and i and h[i-1][0]=="agent" and
                "reason" in h[i-1][1].get("kwargs",{}).get("content","").lower() and
                re.fullmatch(r"i no longer (?:need|want) (?:the|this) item[.! ]*",text.strip(),re.I)):
            view[i]=(role,"I no longer need it.")
    if view==h:
        return space
    z=build_space(view, None, resolved=oid)
    if (z["operation"]==CANCEL and z["oid"]==oid and len(z["choices"])==1 and
            ticket(h,z["choices"][0])):
        return z
    return space


class Steps(Pre):
    def __init__(self, arm, *args):
        super().__init__("v41",*args)
        self.stage=arm=="v42"

    def advance(self,h):
        q=super().advance(h)
        if q==say(ASK_ITEMS) and not any(
                r=="agent" and a in (say(ASK_ORDER),say(ASK_ONE)) for r,a in h):
            lines=[s for r,s in h if r=="customer"]
            if (any(intent_cancel.search(s) for s in lines) and not any(ID.search(s) for s in lines)
                    and not any(re.search(r"\b(?:forgot|don't know|remember|unsure)\b",s,re.I) for s in lines)):
                self.note("prefer_order_id",index=len(h))
                return say(ASK_ORDER)
        return q

    def plan(self,h,prior):
        from .pre_clauses import refine
        s=super().plan(h,prior)
        if not self.oid or s.get("blocked"):
            return s
        if s["operation"] in (CHANGE,EXCHANGE):
            z=refine(h,prior,self.oid,s)
        else:
            z=reason(h,prior,self.oid,s)
        if z!=s:
            self.note("scope_rebuild",index=len(h),read=bool(z.get("read")))
            self.focus=False if z.get("blocked") else z.get("focus")
            self.request=(z.get("missing"),z["prompt"]) if z.get("prompt") and not z.get("blocked") else None
        return z

    def finalize(self,h,left,a):
        if self.stage and choose(h,a,left(),self.expired is not None)=="verify":
            self.form="status"
            self.note("confirm_mode",index=len(h),mode="status")
            # 不再选择文案。计时、补问、范围、预检与许可均调用原版 Follow。
            from .link_follow import Follow
            return Follow.finalize(self,h,left,a)
        return super().finalize(h,left,a)


def make(arm,*args):
    if arm not in ("bind42","v42"):
        raise ValueError(arm)
    return Steps(arm,*args)
