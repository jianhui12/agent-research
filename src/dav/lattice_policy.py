"""按可达域计算逐件问题和整单提案，共用原版一次性许可。"""
from collections import Counter
from heapq import heappop, heappush
from math import prod
import re

from .choice_context import charge_gap
from .choice_propose import Proposal
from .choice_revision import reask
from .conflict_profile import matched
from .intent_scope import ticket
from .lattice_bind import (CHANGE_WORD, MANY, bind, operation, payment, restricted, split_rows, turns)
from .link_follow import Follow
from .open_intake import ASK_LOGIN
from .op_policy import action, records, say
from .tx_policy import key


def top(domains, costs, cap=12):
    """每个局部域已按代价排序，惰性枚举代价和最小的前 cap 个向量。"""
    if not domains or not all(domains):
        return
    zero=(0,)*len(domains)
    q=[(sum(row[0] for row in costs),zero)]
    seen={zero}
    for _ in range(cap):
        if not q:
            return
        score,at=heappop(q)
        yield [row[i] for row,i in zip(domains,at)]
        for j,i in enumerate(at):
            nxt=at[:j]+(i+1,)+at[j+1:]
            if i+1<len(domains[j]) and nxt not in seen:
                seen.add(nxt)
                heappush(q,(score-costs[j][i]+costs[j][i+1],nxt))


def factors(items,selected,cats,state,doubt):
    domains,costs,queries=[],[],[]
    hard=missing=0
    for j in selected:
        item,cat=items[j],cats[j]
        attrs=item["options"]
        domain=[]
        for sku,rec in cat.items():
            vals=rec["options"]
            if (sku==item["item_id"] or rec["available"] is not True or
                    any(v is not None and vals[k]!=v for k,(v,_) in state[j].items() if k not in doubt[j])):
                continue
            edits=sum(v!=attrs[k] for k,v in vals.items())
            domain.append((edits,sku))
        domain.sort()
        domains.append([s for _,s in domain])
        costs.append([c for c,_ in domain])
        gap=[k for k in attrs if k not in state[j]]
        missing+=len(gap)
        hard+=len(doubt[j])+int(not domain)
        if doubt[j] or not domain:
            queries.append((item["name"],list(attrs)))
        elif gap:
            # 单字段最坏剩余域大小。用最小者优先，但允许用户一轮提供全部缺失条件。
            def worst(k):
                return max(Counter(cat[s]["options"][k] for _,s in domain).values())
            queries.append((item["name"],sorted(gap,key=lambda k:(worst(k),k))))
    return domains,costs,queries,missing,hard


def assemble(h,oid,prior,after,local,project=None):
    uid,profile,orders=matched(h)
    if not uid or not profile or oid not in orders or oid not in profile["orders"]:
        return None
    order=orders[oid]
    rows=list(turns(h))
    if project:
        rows=project(rows,order,prior)
    texts=[s for _,s in rows]
    op=operation(texts,order["status"])
    if not op:
        return None
    out=dict(oid=oid,operation=op,read=None,choices=[],missing="item",lattice=True)
    if restricted(texts,oid) or prior and (prior["name"]!=op or prior["kwargs"]["order_id"]!=oid):
        return dict(out,blocked=True)
    items=order["items"]
    selected,chunks=split_rows(rows,items)
    minimum=3 if any(re.search(r"\b(?:3|three) items\b",s) for s in texts) else (
        2 if any(MANY.search(s) for s in texts) else 1)
    if len(selected)<minimum or len(selected)>4:
        return dict(out,prompt="Which items should I change? Please give each product name and all desired features.")
    ids=[items[i]["item_id"] for i in selected]
    if (len({items[j]["product_id"] for j in selected})!=len(ids) or
            prior and not set(prior["kwargs"]["item_ids"])<=set(ids)):
        raise ValueError("nonunique products or lost scope")
    known=list(records(h))
    cats={}
    for j in selected:
        pid=items[j]["product_id"]
        request=action("get_product_details",product_id=pid)
        viewed=[r for a,r in known if a==request]
        if not viewed:
            return dict(out,read=request)
        if len(viewed)!=1 or viewed[0]["product_id"]!=pid or not viewed[0]["variants"]:
            raise ValueError("catalog mismatch")
        cats[j]=viewed[0]["variants"]
    state,doubt=bind(items,selected,cats,chunks,local,after)
    domains,costs,queries,gaps,hard=factors(items,selected,cats,state,doubt)
    method=payment(texts,profile,order,op,(prior or {}).get("kwargs",{}))
    plans=[]
    if method:
        for sku in top(domains,costs):
            a=action(op,order_id=oid,item_ids=ids,new_item_ids=sku,payment_method_id=method)
            if ticket(h,a):
                plans.append(a)
    pay=not method or bool(plans and charge_gap(h,plans[0]))
    shape=dict(items=ids,domains=domains,width=prod(map(len,domains)),conflicts=hard,gaps=gaps,
               mode="local" if local else "persistent",
               support=[{k:i for k,(_,i) in state[j].items()} for j in selected])
    out.update(scope=shape,choices=plans,needs=queries,pay=pay,
               missing="variant" if queries else "payment" if pay else None,
               supported=all(any(v is not None for v,_ in state[j].values()) for j in selected))
    if project:
        out["tables"]=[[cats[j][sku]["options"] for sku in domain] for j,domain in zip(selected,domains)]
        out["names"]=[items[j]["name"] for j in selected]
        out["basket"]=len(items)
    if not plans and not queries and not pay:
        out.update(blocked=True,missing="other")
    if len(plans)>1 and not out["missing"]:
        out["missing"]="review"
    return out


def question(space,asked):
    if space.get("prompt"):
        return space["prompt"]
    pay="Which payment method should I use for any price difference?"
    lines=[name+" ("+", ".join(keys)+")" for name,keys in space["needs"]]
    if not lines:
        return pay if space["pay"] else None
    ending=" "+pay if space["pay"] else ""
    prompts=["What exact specifications do you want for "+" and ".join(lines)+
             "? Please give all those values, one product per line."+ending,
             "Please complete these replacement details separately: "+"; ".join(lines)+"."+ending]
    return next((p for p in prompts if p not in asked),None)


def decide(space,slots,asked,active,renew):
    if slots<3 or space.get("blocked"):
        return "stop","guard",None
    shape=space.get("scope",{})
    plans=space["choices"]
    hard=not plans or space.get("pay") or shape.get("conflicts")
    if not hard and not shape.get("gaps"):
        return "propose","resolved",None
    can_ask=active and slots>=4 and len(asked)<3
    if can_ask:
        q=question(space,asked)
        if q and q not in asked:
            return "ask",space.get("missing") or "check",q
    # 只有唯一可行规格且各件都有实际证据时才允许不完整提案。修订不做此推断。
    if (not hard and space.get("supported") and not renew and shape.get("width")==1):
        return "propose","singleton",None
    return "stop","unresolved",None


class Lattice(Proposal):
    def __init__(self,arm,*args):
        if arm not in ("v47","local47","noask47","freeze47"):
            raise ValueError(arm)
        super().__init__("freeze46" if arm=="freeze47" else "v46",*args)
        self.lattice_arm=arm

    def advance(self,h):
        q=super().advance(h)
        if (len(h)==1 and q and q["name"]=="respond" and
                q["kwargs"]["content"].startswith(ASK_LOGIN) and
                CHANGE_WORD.search(h[0][1].lower()) and not re.search(r"\b(?:return|cancel)",h[0][1],re.I)):
            return say(ASK_LOGIN+" Please also give each item name with all its desired features, "
                       "and the payment method for any price difference.")
        return q

    def plan(self,h,prior):
        try:
            z=assemble(h,self.oid,prior,self.expired["index"] if prior else None,
                       self.lattice_arm=="local47",getattr(self,"project",None))
        except (ValueError,KeyError,TypeError,AttributeError,IndexError):
            z=dict(oid=self.oid,operation=None,choices=[],read=None,missing="other",blocked=True,lattice=True)
        if z is None:
            return super().plan(h,prior)
        if "scope" in z:
            self.note("scope47",index=len(h),**z["scope"])
        self.current=z
        return z

    def _select(self,h,left,ready):
        s=self.current
        if not s.get("lattice"):
            return super()._select(h,left,ready)
        slots=self.limit-len(h)//2
        choice,reason,prompt=decide(s,slots,self.asked,self.lattice_arm!="noask47",bool(self.expired))
        plans=s["choices"]
        if choice=="propose" and (not ticket(h,plans[0]) or self.duplicate(h,plans[0])):
            choice,reason="stop","invalid_or_duplicate"
        self.note("action47",index=len(h),left=slots,action=choice,reason=reason)
        if choice=="ask":
            if left()<5.:
                return self.block_time(h,"preference")
            self.waiting=len(h)
            self.asked.add(prompt)
            self.note("open_ask",index=len(h),field=reason)
            return say(prompt)
        if choice!="propose":
            return self.pause()
        plan=plans[0]
        same=self.expired and key(self.expired["action"])==key(plan)
        if same and not reask(h,self.expired,plan):
            return self.pause()
        mode="retry" if same else "renew" if self.expired else "offer"
        self.form=self.form_for(mode,False)
        self.note("confirm_mode",index=len(h),mode=mode)
        a=Follow.finalize(self,h,left,plan)
        if same and self.ticket:
            self.repeated=True
        return a
