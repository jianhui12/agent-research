"""按商品归属偏好后联合重建一笔换货。未签发授权，不访问评测标签。"""
from itertools import product
from math import prod
import re

from .conflict_preference import norm
from .conflict_profile import matched
from .intent_scope import ticket
from .open_facets import solve
from .open_intake import EMAIL, target
from .open_policy import Open
from .open_space import _method_ids, _operation, build_space, EXCHANGE
from .op_policy import action, records, say


MIXED = re.compile(r"\b(?:return|cancel|deliver to|ship to|change my address|different order|"
                   r"another order|other order|remove|leave out|exclude|except|drop|"
                   r"do not proceed|don't proceed|hold off|wait|stop|withdraw|never mind|pause)\b")
ASK = "For the "
KNOWN = {"v38","flat38","passive38","fixed38","freeze38"}


def relevant(h):
    """公开查找身份的问答不作为商品描述。仍由外层检查停止和撤回。"""
    for i,(r,t) in enumerate(h):
        if r != "customer":
            continue
        prev = h[i-1][1] if i and h[i-1][0]=="agent" else {}
        q = prev.get("kwargs",{}).get("content","")
        s = EMAIL.sub(" ",norm(t))
        if ("email" in q.lower() or "zip code" in q.lower()) and not re.search(
                r"\b(exchange|swap|replace|return|cancel|actually|instead|stop|don't|wait|hold off)\b",s):
            continue
        s = re.sub(r"#?\bw\d+\b"," ",s).strip(" ,.")
        if s:
            yield q,s


def named(text, items):
    hits = []
    for x in items:
        for k in ("name","item_id"):
            match = re.search(r"(?<!\w)"+re.escape(norm(x[k]))+r"(?!\w)",text)
            if match:
                hits.append((match.start(),match.end(),x))
                break
    return sorted(hits,key=lambda v:v[0])


def group(turns, items):
    selected, evidence = [], {}
    for q,s in turns:
        hits = named(s,items)
        if any(a[1]>b[0] for a,b in zip(hits,hits[1:])):
            return [], {}
        for j,(start,end,item) in enumerate(hits):
            k = item["item_id"]
            if k not in evidence:
                selected.append(item)
                evidence[k] = []
            # 长句按商品名分段；禁止将多件共同前缀的属性错配第一件。
            if not j and len(hits)>1 and not re.fullmatch(
                    r"(?:i |we |would |want |need |like |to |please |actually |make |change |exchange |swap |replace |a |an |my |"
                    r"the |both |for |and |i'd |these |items |[,:. ])*",s[:start]):
                return [], {}
            piece = s[(0 if len(hits)==1 else start):hits[j+1][0] if j+1<len(hits) else len(s)]
            piece = (piece[:start]+piece[end:]) if len(hits)==1 else piece[end-start:]
            if piece.strip(" ,.:") and not re.fullmatch(
                    r"(?:(?:hi|there|hello|please|i|i'd|would|like|to|exchange|an?|my|some|the|"
                    r"of|both|pair|couple|and|items|need|want|replace|swap)\b|[\s!.,:])*",piece):
                evidence[k].append(piece)
        if not hits:
            focus = [x for x in selected if q.startswith(ASK+x["name"]+",")]
            if len(selected)==1 or len(focus)==1:
                evidence[(focus or selected)[0]["item_id"]].append(s)
            elif len(selected)>1 and not re.fullmatch(
                    r"(?:(?:yes but|no|actually)[, ]+)?(?:please )?(?:use |pay with )?(?:my )?"
                    r"(?:original (?:payment method|card)|paypal|gift card|credit card|"
                    r"gift_card_\w+|credit_card_\w+|paypal_\w+)(?: instead)?[. !]*",s):
                return [], {}
    return selected, evidence


def joint(h, prior):
    turns = list(relevant(h))
    texts = [s for q,s in turns]
    if _operation(texts, (prior or {}).get("name")) != EXCHANGE:
        return
    oid = target(h)
    uid, profile, orders = matched(h)
    if not uid or not profile or not oid or orders[oid].get("status")!="delivered":
        return
    result = dict(oid=oid,operation=EXCHANGE,read=None,choices=[],missing="item",focus=None)
    old = (prior or {}).get("kwargs",{})
    if (any(MIXED.search(s) for s in texts) or old.get("order_id",oid)!=oid or
            len({v.lower() for r,s in h if r=="customer" for v in re.findall(r"\bW\d+\b",s,re.I)})>1):
        return dict(result,missing="other",blocked=True)
    order = orders[oid]
    selected, pieces = group(turns,order["items"])
    if (not 1 <= len(selected) <= 3 or (len(selected)==1 and any(re.search(
            r"\b(both|two items|couple of items|another item|other items)\b",s) for s in texts))
            or len({x["product_id"] for x in selected})!=len(selected)):
        return result
    ids = [x["item_id"] for x in selected]
    if old and old.get("item_ids")!=ids:
        return dict(result,missing="item",blocked=True)
    catalogs = []
    for x in selected:
        req = action("get_product_details",product_id=x["product_id"])
        seen = [y for a,y in records(h) if a==req]
        if not seen:
            return dict(result,read=req,missing="variant")
        cat = seen[-1]
        if not isinstance(cat,dict) or cat.get("product_id")!=x["product_id"] or not cat.get("variants"):
            return dict(result,missing="variant",blocked=True)
        catalogs.append(cat["variants"])
    sets = [solve(x,cat,pieces[k]) for x,cat,k in zip(selected,catalogs,ids)]
    if any(row["blocked"] for row in sets):
        return dict(result,missing="other",blocked=True)
    focus = next((i for i,row in enumerate(sets) if not row["ids"]),None)
    if focus is None:
        focus = next((i for i,row in enumerate(sets) if len(row["ids"])>1),None)
    if focus is not None:
        x = selected[focus]
        fields = sets[focus]["missing"] or list(x["options"])
        result.update(missing="variant",focus=(x["name"],fields))
        if not all(row["ids"] for row in sets) or prod(len(row["ids"]) for row in sets)>6:
            return result
    paid = order["payment_history"]
    if len(paid)!=1 or paid[0]["transaction_type"]!="payment":
        return dict(result,missing="payment",blocked=True)
    methods = _method_ids(texts,profile["payment_methods"],paid[0]["payment_method_id"],EXCHANGE,old)
    if len(methods)!=1:
        return dict(result,missing="payment")
    for replacements in product(*(row["ids"] for row in sets)):
        proposal = action(EXCHANGE,order_id=oid,item_ids=ids,new_item_ids=list(replacements),
                          payment_method_id=methods[0])
        if ticket(h,proposal):
            result["choices"].append(proposal)
    if focus is None:
        result["missing"] = None if result["choices"] else "payment"
    return result


class Joint(Open):
    def __init__(self, arm, *args):
        super().__init__(arm.replace("38","37"),*args)
        self.flat = arm=="flat38"
        self.focus = None

    def plan(self,h,prior):
        try:
            space = joint(h,prior) or build_space(h,prior)
        except (TypeError, KeyError, AttributeError, IndexError, ValueError):
            space = dict(oid=None,operation=None,choices=[],missing="other",read=None,blocked=True)
        self.focus = space.get("focus")
        if space.get("blocked"):
            self.focus = False
        return space

    def clarify(self,h,left,field,choices):
        if self.focus is False:
            return self.pause()
        if not self.focus or field!="variant" or self.flat:
            return super().clarify(h,left,field,choices)
        name, labels = self.focus
        mark = (field,name)
        if (self.variant=="passive37" or str(mark) in self.asked or len(self.asked)>=3 or
                left()<4 or 18-len(h)//2<4):
            return
        self.asked.add(str(mark))
        self.waiting = len(h)
        if self.anchor is None and choices:
            self.anchor=choices
        self.note("open_ask", index=len(h), field=field)
        return say(ASK+name+", what would you like for "+", ".join(labels)+
                   "? Please tell me the new specifications and what should stay the same.")

    def fallback(self,h,left,space):
        if space.get("operation")!=EXCHANGE:
            return super().fallback(h,left,space)
        # 不能把多件问题交给单件草案猜测。模型只能澄清，完整组合必须经联合重构。
        a = self.actor(h,left)
        self.record_candidate(h,"draft",a)
        return a if a["name"]=="respond" else self.pause()


def make(arm,*args):
    if arm not in KNOWN:
        raise ValueError(arm)
    return Joint(arm,*args)
