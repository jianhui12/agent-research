"""订单定位、偏好获取和写入许可分别判定。"""
from collections import defaultdict
import re
from .link_bundle import bundle, FORGOT
from .link_location import locate
from .link_policy import Link
from .link_sample import inventory, PANEL_SEED, seed
from .open_intake import ASK_LOGIN
from .open_space import build_space, CANCEL
from .op_policy import say, WRITES


ARMS = "plain v38 v39 late40 long40 freeze40 clone_v40 fresh_1_v40 fresh_2_v40 v40".split()


def remaining(pool,exclude):
    buckets=defaultdict(list)
    for t in pool:
        if t["group"] not in exclude:
            buckets[t["group"]].append(t)
    chosen=[min(rows,key=lambda r:(seed(PANEL_SEED,"standalone",r["index"]),r["index"]))
            for rows in buckets.values()]
    return [{k:v for k,v in t.items() if k not in ("several","kind")} for t in
            sorted(chosen,key=lambda t:(seed(PANEL_SEED,"lk40",t["id"]),t["id"]))]


def study(root,name):
    if name!="lk40":
        raise ValueError(name)
    panels,info,pool,exclude=inventory(root,include_pool=True)
    exclude |= {x["group"] for p in panels.values() for x in p}
    rows=remaining(pool,exclude)
    if len(rows)!=18 or len({r["group"] for r in rows}-exclude)!=18:
        raise ValueError("unexpected follow-up pool")
    return dict(smoke=panels["smoke"],dev=rows)


def collect_early(s):
    if re.search(r"\bcancel\w*\b",s):
        if re.search(r"\b(?:mistake|no longer|accident\w*)\b",s):
            return "If you know the order number, please include it."
        return "Please also tell me the reason for cancelling and the order number if known."
    if re.search(r"\b(?:return\w*|refund)\b",s):
        return "Please also name all the items to return and where the refund should go."
    if re.search(r"\b(?:exchang\w*|chang\w*|modif\w*|swap\w*|replace\w*)\b",s):
        return "Please also name each item and what you want changed for each one."
    return "Please also describe what you need help with. I can check your existing orders."


class Follow(Link):
    def __init__(self,arm,*args):
        super().__init__("freeze39" if arm=="freeze40" else "v39",*args)
        self.form="dispatch" if arm=="long40" else "brief"
        self.early=arm!="late40"
        self.oid=None

    def memory(self):
        return super().memory()+[self.oid]

    def advance(self,h):
        q,oid=locate(h)
        if self.early and len(h)==1 and q==say(ASK_LOGIN):
            self.note("early_intake",index=len(h))
            return say(ASK_LOGIN+" "+collect_early(h[0][1].lower()))
        if q:
            return q
        if not oid or (self.oid and oid!=self.oid):
            self.note("scope_unresolved",index=len(h))
            return self.pause()
        self.oid=oid

    def plan(self,h,prior):
        request,oid=locate(h)
        if request or not oid or oid!=self.oid:
            return dict(oid=None,operation=None,choices=[],read=None,missing="order",blocked=True)
        s=bundle(h,prior,oid)
        if not s:
            s=build_space(h,prior,resolved=oid,metadata=FORGOT)
        self.focus=False if s.get("blocked") else s.get("focus")
        return s

    def finalize(self,h,left,a):
        if a["name"] in WRITES and a["kwargs"].get("order_id")!=self.oid:
            return self.pause()
        return super().finalize(h,left,a)

    def fallback(self,h,left,space):
        if space.get("blocked"):
            return self.pause()
        a=super().fallback(h,left,space)
        if a["name"]=="respond" and not self.ticket and any(
                r=="agent" and b==a for r,b in h):
            return self.pause()
        return a


def make(arm,*args):
    if arm not in ("v40","late40","long40","freeze40"):
        raise ValueError(arm)
    return Follow(arm,*args)
