"""Transaction decisions use public messages and local state only."""
import json
import re
from .op_policy import V19,build as old,action,lookup,admissible,account,words,records,say,WRITES


def key(a):
    return json.dumps(a,sort_keys=True,separators=(",",":"))


class V20(V19):
    def __init__(self,*args):
        super().__init__(*args)
        self.sent=set()

    def run(self,h,left):
        reply=super().run(h,left)
        if self.ticket:
            token=key(self.ticket[2])
            if token in self.sent:
                self.note("repeat_block")
                self.ticket=None
                return say("This request is still on hold. Which detail should I change or explain before submitting it?")
            self.sent.add(token)
        return reply


def system_read(h,a):
    if a["name"]!="respond":
        return
    s=a["kwargs"]["content"].lower()
    if "?" not in s or not re.search(r"\b(?:item|product|sku)\s*(?:id|number|code)s?\b",s):
        return
    text=words(h)
    if not re.search(r"\b(exchange|swap|replace|change|modify)\b",text):
        return
    options={v["product_id"] for o in lookup(h)[2].values() for v in o.get("items",[])
             if re.search(r"\b"+re.escape(v["name"].lower())+r"\b",text)}
    if len(options)!=1:
        return
    read=action("get_product_details",product_id=options.pop())
    if not any(b==read for b,_ in records(h)):
        return read


class V21(V20):
    def plan(self,h,left):
        a=super().plan(h,left)
        read=system_read(h,a)
        if read:
            self.note("system_read")
        return read or a


def shortfall(h,a):
    if a["name"]!="modify_pending_order_payment" or any(b["name"] in WRITES for b,_ in records(h)):
        return False
    k=a["kwargs"]
    pm=k.get("payment_method_id")
    if not isinstance(pm,str) or not admissible(h,a):
        return False
    payments=lookup(h)[2][k["order_id"]]["payment_history"]
    card=account(h).get("payment_methods",{}).get(pm,{})
    if len(payments)!=1 or payments[0].get("transaction_type")!="payment" or card.get("source")!="gift_card":
        return False
    x,y=card.get("balance"),payments[0].get("amount")
    return all(type(v) in (int,float) for v in (x,y)) and x<y


class V22(V21):
    def plan(self,h,left):
        a=super().plan(h,left)
        if shortfall(h,a):
            self.note("shortfall")
            return say("That gift card cannot cover the full payment. The order is unchanged. "
                       "Would you prefer another payment method on your account, or keep the original payment?")
        return a


def next_order(h):
    allowed=set(account(h).get("orders",[]))
    mentioned=list(dict.fromkeys("#"+s.upper() for s in re.findall(r"\b(w\d+)\b",words(h))))
    if len(mentioned)<2 or not set(mentioned)<=allowed:
        return
    done=[a for a,_ in records(h)]
    for oid in mentioned:
        read=action("get_order_details",order_id=oid)
        if read not in done:
            return read


class V23(V22):
    def plan(self,h,left):
        read=next_order(h)
        if read:
            self.note("next_order")
            return read
        return super().plan(h,left)


from .op_policy import assent,approval


def cancellation_chain(h):
    """Only explicitly named pending orders and one common reason. No batch consent."""
    orders=lookup(h)[2]
    allowed=set(account(h).get("orders",[]))
    for i in range(len(h)-1,-1,-1):
        role,s=h[i]
        if role!="customer" or approval(s) or assent(s):
            continue
        s=s.lower().replace("’","'")
        if (not re.search(r"\bcancel\b",s)
                or re.search(r"\b(not|never|except|don't|unless|if|only|instead|or|but|keep|modify|change|wait)\b|\?",s)):
            return []
        ids=list(dict.fromkeys("#"+x.upper() for x in re.findall(r"\b(w\d+)\b",s)))
        reasons=[r for p,r in [(r"\bmistakes?\b","ordered by mistake"),
                                (r"\bno longer needed\b","no longer needed")] if re.search(p,s)]
        if not ids or len(reasons)!=1 or not set(ids)<=allowed:
            return []
        done=[]
        for a,r in records(h[i:]):
            if a["name"] in WRITES:
                if (a["name"]!="cancel_pending_order" or not isinstance(r,dict) or r.get("status")!="cancelled"
                        or r.get("order_id")!=a["kwargs"].get("order_id")):
                    return []
                done.append(r["order_id"])
        if done!=ids[:len(done)]:
            return []
        rest=ids[len(done):]
        if not all(orders.get(x,{}).get("status")=="pending" for x in rest):
            return []
        if any(a["name"] in WRITES and a["kwargs"].get("order_id") in rest for a,_ in records(h)):
            return []
        return [action("cancel_pending_order",order_id=x,reason=reasons[0]) for x in rest]
    return []


class V24(V23):
    def plan(self,h,left):
        ready=cancellation_chain(h)
        if ready and key(ready[0]) not in self.sent:
            self.note("compiled",count=len(ready))
            return ready[0]
        return super().plan(h,left)


def linked_yes(h,ticket):
    if not ticket:
        return
    i,ask,a=ticket
    if (len(h)!=i+2 or h[i]!=("agent",ask) or h[-1][0]!="customer"
            or a["name"]!="cancel_pending_order" or not admissible(h,a)):
        return
    s=re.sub(r"[\s.,!]+"," ",h[-1][1].lower().replace("’","'")).strip()
    if not re.fullmatch(r"yes (?:that's|that is|this is) (?:correct|right) (?:too|as well) (?:please )?(?:proceed|go ahead)",s):
        return
    prev=[(b,r) for b,r in records(h[:i]) if b["name"] in WRITES]
    if not prev:
        return
    b,r=prev[-1]
    if (b["name"]==a["name"] and isinstance(r,dict) and r.get("status")=="cancelled"
            and r.get("order_id")==b["kwargs"]["order_id"]!=a["kwargs"]["order_id"]
            and lookup(h)[0]==r.get("user_id") and identity_matches(h,a)):
        return a


def identity_matches(h,a):
    return a["kwargs"]["order_id"] in account(h).get("orders",[])


class V25(V24):
    def run(self,h,left):
        agreed=linked_yes(h,self.ticket)
        if agreed:
            self.ticket=None
            self.note("linked")
            self.note("redeem")
            return agreed
        ans=super().run(h,left)
        if self.trace and self.trace[-1]["kind"]=="repeat_block" and ans["name"]=="respond":
            prior=[e for role,e in h if role=="agent" and e==ans]
            if prior:
                self.note("stop_repeat")
                return say("I have paused this change because the exact request is still unclear. "
                           "I will not submit it without fresh, unambiguous approval.")
        return ans


def missing_group(h):
    """Do not fill unspecified items or authorize a substitute."""
    text=words(h)
    if not re.search(r"\b(exchange|swap|replace|change|modify|changes)\b",text):
        return []
    prior=list(records(h))
    locked={a["kwargs"].get("order_id") for a,r in prior if a["name"] in WRITES and
            isinstance(r,dict) and r.get("status") not in ("delivered","pending")}
    candidates=[]
    for oid,o in lookup(h)[2].items():
        if oid in locked or o["status"] not in ("delivered","pending"):
            continue
        ids=list(dict.fromkeys(v["product_id"] for v in o.get("items",[])
                               if re.search(r"\b"+re.escape(v["name"].lower())+r"\b",text)))
        if len(ids)>1:
            candidates.append(ids)
    if len(candidates)!=1:
        return []
    seen=[a for a,r in prior]
    return [read for p in candidates[0] if (read:=action("get_product_details",product_id=p)) not in seen]


class V26(V25):
    def group_step(self,h,left,pending):
        self.note("bundle",missing=len(pending))
        return pending[0]

    def plan(self,h,left):
        pending=missing_group(h)
        if pending:
            a=self.group_step(h,left,pending)
            if a:
                return a
        return super().plan(h,left)


def constraints(h):
    s=next((x.lower() for t,x in reversed(h) if t=="customer"),"")
    for o in lookup(h)[2].values():
        for v in o.get("items",[]):
            s=s.replace(v["name"].lower()," ")
    return len(set(re.findall(
        r"\b(?:red|green|blue|silver|white|pink|black|gold|brown|yellow|purple|size|color|"
        r"capacity|type|screen|storage|material|ventilation|width|length|with|feature|plastic|"
        r"metal|glass|leather|cotton|mesh|fixed|[0-9]+(?:\.[0-9]+)?\s*(?:gb|mb|tb|inch|cm|ml))\b",s)))


def opportunity(seconds,steps,cost,actions):
    return max(0.,min(1.,(seconds-cost+1)/2)) if steps>=actions else 0.


def group_gain(count,features,t,b):
    # A conditional, bounded upgrade to the success proxy, not a fitted posterior.
    change=min(.8,features/(features+count))
    later=.42*opportunity(t,b,4.2,3)
    check=(.42+.32*change)*opportunity(t,b,4.2+1.40*count,3+count)-.02*count
    return check-later


class V27(V26):
    use_group=True

    def group_step(self,h,left,pending):
        if not self.use_group:
            return super().group_step(h,left,pending)
        f=constraints(h)
        t,b=left(),18-len(h)//2
        gain=group_gain(len(pending),f,t,b)
        self.note("inspect_group" if gain>0 else "skip_group",f=f,t=t,b=b,gain=gain,count=len(pending))
        if gain>0:
            return super().group_step(h,left,pending)


from .op_policy import confidence,routes


def supported(h,a):
    k=a["kwargs"]
    s=next((x.lower() for t,x in reversed(h) if t=="customer"),"")
    if re.search(r"\b(not|never|instead|except|without|if|unless|don't|avoid|or)\b",s):
        return False
    if a["name"]=="modify_pending_order_payment":
        pm=k.get("payment_method_id")
        return (isinstance(pm,str) and pm in account(h).get("payment_methods",{})
                and bool(re.search(r"(?<!\w)"+re.escape(pm.lower())+r"(?!\w)",s))
                and not shortfall(h,a))
    if a["name"]=="modify_pending_order_address":
        return all(isinstance(k.get(f),str) and k[f].strip() and k[f].lower() in s
                   for f in ("address1","city","state","zip"))
    return False


def tail_need(h,a):
    """A visible outstanding order or a distinct requested item change."""
    done={b["kwargs"].get("order_id") for b,r in records(h) if b["name"] in WRITES
          and isinstance(r,dict)}
    oid=a["kwargs"].get("order_id")
    text=words(h)
    mentioned={"#"+v.upper() for v in re.findall(r"\b(w\d+)\b",text)}
    if (mentioned & set(account(h).get("orders",[])))-done-{oid}:
        return 1
    if a["name"] in ("modify_pending_order_address","modify_pending_order_payment"):
        items=lookup(h)[2].get(oid,{}).get("items",[])
        return int(any(v["name"].lower() in text for v in items))
    return 0


def margin(q,t,b,late,more):
    # An extra explicit transaction needs its own request, consent and write.
    return routes(q,t-3.7*more,b-3*more,late)


class V28(V27):
    tail=True
    boundary=True

    def allocate(self,h,draft):
        if not self.boundary or draft["name"] not in WRITES or not admissible(h,draft):
            return super().allocate(h,draft)
        t,b=self.clock(),18-len(h)//2
        late=sum(r=="customer" for r,x in h)>=5
        prior=confidence(h,draft)
        q=.96 if supported(h,draft) else prior
        depth=tail_need(h,draft) if self.tail else 0
        direct,review=margin(q,t,b,late,depth)
        x,y=margin(prior,t,b,late,0)
        u,v=margin(q,t,b,late,0)
        self.note("pay_review" if review>direct else "save_review",quality=q,prior=prior,
                  more=depth,t=t,b=b,margin=review-direct,old=y-x,short=v-u)
        return review>direct


class NoTail28(V28):
    tail=False


STATUS={
    "cancel_pending_order":("cancelled","has been cancelled"),
    "modify_pending_order_payment":("pending","has an updated payment method"),
    "modify_pending_order_address":("pending","has an updated shipping address"),
    "modify_pending_order_items":("pending (item modified)","has updated items"),
    "return_delivered_order_items":("return requested","has a return request on file"),
    "exchange_delivered_order_items":("exchange requested","has an exchange request on file")}


def receipt(h):
    if len(h)<2 or h[-1][0]!="tool" or h[-2][0]!="agent":
        return
    a=h[-2][1]
    name=a["name"]
    if name not in STATUS or cancellation_chain(h):
        return
    u,_,orders=lookup(h)
    record=next((r for b,r in records(h[-2:])),None)
    k=a["kwargs"]
    oid=k.get("order_id")
    state,label=STATUS[name]
    if (not u or not isinstance(oid,str) or oid not in orders or not isinstance(record,dict)
            or record.get("user_id")!=u or record.get("order_id")!=oid or record.get("status")!=state):
        return
    if name=="modify_pending_order_payment" and not any(
            e.get("payment_method_id")==k.get("payment_method_id") and e.get("transaction_type")=="payment"
            for e in record.get("payment_history",[])[1:]):
        return
    if name=="modify_pending_order_address" and not all(k.get(f) and record.get("address",{}).get(f)==k[f]
                                                        for f in ("address1","city","zip")):
        return
    return say("Order "+oid+" "+label+". Is there anything else you need for this or another order?")


class V29(V28):
    def plan(self,h,left):
        msg=receipt(h)
        if msg:
            self.note("receipt")
            return msg
        return super().plan(h,left)


class Fixed29(V29):
    use_group=False

    def allocate(self,h,draft):
        return self.fixed_review(h,draft)


class Static29(V29):
    use_group=False
    boundary=False


class NoTail29(V29):
    tail=False


class AllGroup29(V29):
    use_group=False


TABLE={"v29":V29,"static29":Static29,"fixed29":Fixed29,"noTail29":NoTail29,"allGroup29":AllGroup29,"v28":V28,"noTail28":NoTail28,"v27":V27,"v26":V26,"v25":V25,"v24":V24,"v23":V23,"v22":V22,"v21":V21,"v20":V20}


def build(arm,*args):
    if arm.endswith("49"):
        from .lattice_draft import Draft
        return Draft(arm,*args)
    if arm.endswith("48"):
        from .lattice_review import Review
        return Review(arm,*args)
    if arm.endswith("47"):
        from .lattice_policy import Lattice
        return Lattice(arm,*args)
    if arm.endswith("46"):
        from .choice_propose import Proposal
        return Proposal(arm,*args)
    if arm.endswith("45"):
        from .choice_context import Context
        return Context(arm,*args)
    if arm.endswith("44"):
        from .choice_policy import Policy
        return Policy(arm,*args)
    if arm=="v43":
        from .pre_verb import Verb
        return Verb(*args)
    if arm.endswith("42"):
        from .pre_steps import make as make42
        return make42(arm,*args)
    if arm.endswith("41"):
        from .pre_policy import make as make41
        return make41(arm,*args)
    if arm.endswith("40"):
        from .link_follow import make as make40
        return make40(arm,*args)
    if arm.endswith("39"):
        from .link_policy import make as make39
        return make39(arm,*args)
    if arm.endswith("38"):
        from .open_joint import make as make38
        return make38(arm,*args)
    if arm.endswith("37"):
        from .open_policy import make as make37
        return make37(arm,*args)
    if arm.endswith("35"):
        from .conflict_profile import make as make35
        return make35(arm,*args)
    if arm.endswith("34"):
        from .conflict_policy import make as make34
        return make34(arm,*args)
    if arm.endswith("33"):
        from .intent_brief import make as make33
        return make33(arm,*args)
    if arm.endswith("32"):
        from .intent_repair import make as make32
        return make32(arm,*args)
    if arm.endswith("31"):
        from .intent_policy import make
        return make(arm,*args)
    if arm.endswith("30"):
        from .suffix_policy import POLICIES
        return POLICIES[arm](*args)
    return TABLE[arm](*args) if arm in TABLE else old(arm,*args)
