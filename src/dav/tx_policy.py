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


TABLE={"v23":V23,"v22":V22,"v21":V21,"v20":V20}


def build(arm,*args):
    return TABLE[arm](*args) if arm in TABLE else old(arm,*args)
