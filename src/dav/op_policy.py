"""Transaction recovery sees public history only. No task, reward or reference access."""
from collections import Counter
import json
import re
from .live_agent import Agent,compact,say,records,WRITES


def action(name,**kwargs):
    return dict(name=name,kwargs=kwargs)


def words(h):
    return " ".join(x.lower() for q,x in h if q=="customer")


def identity(h):
    ids={h[i+1][1].strip() for i,(q,x) in enumerate(h[:-1])
         if q=="agent" and x["name"].startswith("find_user_id_") and h[i+1][0]=="tool"
         and re.fullmatch(r"[\w.-]+",h[i+1][1].strip())}
    return next(iter(ids)) if len(ids)==1 else None


def lookup(h):
    uid=identity(h)
    orders={}
    profile={}
    if uid:
        for a,r in records(h):
            if not isinstance(r,dict) or r.get("user_id")!=uid:
                continue
            if a["name"]=="get_user_details":
                profile=r
            elif a["name"]=="get_order_details" and a["kwargs"].get("order_id")==r.get("order_id"):
                orders[r["order_id"]]=r
    return uid,profile,orders


def admissible(h,a):
    uid,profile,orders=lookup(h)
    k=a["kwargs"]
    name=a["name"]
    if not uid:
        return False
    if name=="modify_user_address":
        return k.get("user_id")==uid
    number=k.get("order_id")
    if not isinstance(number,str) or number not in orders:
        return False
    order=orders[number]
    if order.get("status")!=("delivered" if "delivered" in name else "pending"):
        return False
    if name=="cancel_pending_order":
        return k.get("reason") in ("ordered by mistake","no longer needed")
    if name.endswith("_items"):
        ids=k.get("item_ids")
        if not isinstance(ids,list) or not ids or not all(isinstance(s,str) for s in ids):
            return False
        if not Counter(ids)<=Counter(s["item_id"] for s in order["items"]):
            return False
        if not isinstance(k.get("payment_method_id"),str):
            return False
        if name=="return_delivered_order_items":
            pm=k["payment_method_id"]
            return any(p["payment_method_id"]==pm for p in order["payment_history"]) or (
                pm.startswith("gift_card_") and pm in profile.get("payment_methods",{}))
        return isinstance(k.get("new_item_ids"),list) and len(k["new_item_ids"])==len(ids)
    return name.startswith("modify_pending_order_")


def approval(text):
    return bool(re.fullmatch(r"yes(?:[,\s.!]+(?:please|go ahead|proceed|do it|thank you|that's correct))*[!.\s]*",
                             text.strip().lower()))


def question(a):
    return say("Nothing has been changed. Please check all the items and details: "+
               a["name"].replace("_"," ")+" "+compact(a["kwargs"])+
               ". Do you authorize this transaction? Please reply yes or specify changes.")


class Fixed(Agent):
    def __init__(self,tools,wiki,call):
        super().__init__("v4",tools,wiki,call)
        self.trace=[]
        self.ticket=None

    def note(self,kind,**data):
        self.trace.append(dict(kind=kind,**data))

    def plan(self,h,left):
        return self.propose(h,left)

    def run(self,h,left):
        old=self.ticket
        self.ticket=None
        if old:
            i,ask,a=old
            if len(h)==i+2 and h[i]==("agent",ask) and h[-1][0]=="customer" and approval(h[-1][1]):
                if admissible(h,a):
                    self.note("redeem")
                    return a
            self.note("expired")
        a=self.plan(h,left)
        self.record_candidate(h,"plan",a)
        if a["name"] not in WRITES:
            return a
        if not admissible(h,a):
            self.note("blocked")
            return say("I cannot verify these transaction details yet. Could you check the order and requested changes?")
        ask=question(a)
        self.ticket=(len(h),ask,json.loads(compact(a)))
        self.note("asked")
        return ask


class V10(Fixed):
    def plan(self,h,left):
        uid,profile,orders=lookup(h)
        read=action("get_user_details",user_id=uid)
        if uid and not profile and not orders and re.search(
                r"\b(order|orders|cancel|return|exchange|change|modify|refund|package|swap)\b",words(h)):
            if not any(a==read for a,_ in records(h)):
                self.note("profile")
                return read
        return super().plan(h,left)


def account(h):
    uid=identity(h)
    if not uid:
        return {}
    for a,r in reversed(list(records(h))):
        if a==action("get_user_details",user_id=uid) and isinstance(r,dict) and r.get("user_id",uid)==uid:
            return r
    return {}


def unique_read(h):
    profile=account(h)
    allowed=set(profile.get("orders",[]))
    if not allowed or not re.search(r"\b(cancel|return|exchange|modify|change|refund|order|swap)\b",words(h)):
        return None
    mentioned={"#"+s.upper() for s in re.findall(r"\b(w\d+)\b",words(h))}
    if mentioned and not mentioned<=allowed:
        return None
    eligible=mentioned or allowed
    if len(eligible)!=1 or any(a["name"] in WRITES for a,_ in records(h)):
        return None
    read=action("get_order_details",order_id=next(iter(eligible)))
    return None if any(a==read for a,_ in records(h)) else read


class V11(V10):
    def plan(self,h,left):
        read=unique_read(h)
        if read:
            self.note("unique")
            return read
        return super().plan(h,left)


def outstanding(h,chosen,event):
    if not event or event["index"]!=len(h) or chosen["name"]!="respond":
        return None
    draft=event["draft"]
    msg=chosen["kwargs"]["content"]
    if draft["name"] not in WRITES or not admissible(h,draft):
        return None
    promise="?" not in msg and re.search(r"\b(will|initiated|successfully|processed|completed|has been)\b",msg,re.I)
    return draft if event["vote"]==2 or promise else None


class V12(V11):
    def plan(self,h,left):
        choice=super().plan(h,left)
        retained=outstanding(h,choice,self.event) if getattr(self,'keep',True) else None
        if retained:
            self.note("retained")
            return retained
        return choice


def describe(h,a):
    kw=dict(a["kwargs"])
    order=kw.pop("order_id",None)
    d=lookup(h)[2].get(order,{})
    names={x["item_id"]:x["name"] for x in d.get("items",[])}
    details=[]
    if order:
        details.append("order "+order)
    for key,value in kw.items():
        if key=="item_ids" and isinstance(value,list):
            value=", ".join(str(names.get(v,"item"))+" ("+str(v)+")" for v in value)
        details.append(key.replace("_"," ")+" "+str(value))
    return "I have not submitted this request yet. Please check the full list: "+a["name"].replace("_"," ")+", "+", ".join(details)+". I still need to submit it and check the result. Is everything correct and may I proceed?"


class V13(V12):
    def run(self,h,left):
        a=super().run(h,left)
        if self.ticket:
            i,_,write=self.ticket
            a=say(describe(h,write))
            self.ticket=(i,a,write)
        return a


def assent(text):
    """Only a complete positive utterance, never a substring of a new instruction."""
    s=re.sub(r"[\s.,!]+"," ",text.lower().replace("’","'")).strip()
    if not s.startswith("yes "):
        return s=="yes"
    clause=(r"(?:(?:that(?:'s| is)|everything is|it is) (?:all )?(?:right|correct)|"
            r"that looks (?:right|correct|good)(?: to me)?|"
            r"(?:please |just )?(?:go ahead(?: and submit it)?|submit it|do it|proceed)|"
            r"thanks(?: so much)?|thank you|please|i'm (?:busy|in a hurry))")
    return bool(re.fullmatch("yes(?: "+clause+")+",s))


class V14(V13):
    def run(self,h,left):
        if self.ticket:
            i,ask,a=self.ticket
            if (len(h)==i+2 and h[i]==("agent",ask) and h[-1][0]=="customer"
                    and not approval(h[-1][1]) and assent(h[-1][1]) and admissible(h,a)):
                self.ticket=None
                self.note("assent")
                self.note("redeem")
                return a
        return super().run(h,left)


def product_gap(h,draft):
    if draft["name"] not in ("exchange_delivered_order_items","modify_pending_order_items"):
        return None
    kw=draft["kwargs"]
    number=kw.get("order_id")
    if not isinstance(number,str) or not isinstance(kw.get("item_ids"),list):
        return None
    order=lookup(h)[2].get(number,{})
    for it in order.get("items",[]):
        if it["item_id"] not in kw["item_ids"]:
            continue
        verify=action("get_product_details",product_id=it["product_id"])
        if not any(b==verify for b,_ in records(h)):
            return verify
    return None


class V15(V14):
    def __init__(self,*args):
        super().__init__(*args)
        self.policy.prerequisite=self.before_write

    def before_write(self,h,draft):
        probe=product_gap(h,draft)
        if probe:
            self.note("verify")
        return probe


def confidence(h,a):
    if not admissible(h,a):
        return 0.
    k=a["kwargs"]
    text=words(h)
    if a["name"]=="cancel_pending_order":
        return .96 if k["reason"] in text and "cancel" in text else .56
    if a["name"]=="return_delivered_order_items":
        items=lookup(h)[2][k["order_id"]]["items"]
        selected=[it for it in items if it["item_id"] in k["item_ids"]]
        grounded=all(it["name"].lower() in text for it in selected)
        full=len(items)==len(k["item_ids"]) and re.search(r"\b(all|everything|entire)\b",text)
        return .90 if (grounded or full) and "return" in text else .46
    return .26 if product_gap(h,a) else .64


def routes(q,seconds,steps,late=False,exit_model=True):
    """Expected completion proxy, not a calibrated probability of task success."""
    live=(3/5 if late else 5/9) if exit_model else 1.
    cont=(14/16 if late else 23/26) if exit_model else 1.
    def opportunity(cost,actions):
        if steps<actions:
            return 0.
        return max(0.,min(1.,(seconds-cost+.75)/1.5))
    # Approval, transaction and reporting. Review may induce one more clarification.
    gate=live*(6/8)
    direct=gate*q*opportunity(2.8,3)
    corrected=.97*q+.35*(1-q)
    audited=gate*corrected*(.75*opportunity(4.3,3)+
                             .25*cont*opportunity(6.1,4))-.015
    return direct,audited


class V16(V14):
    exit_model=True

    def __init__(self,*args):
        super().__init__(*args)
        self.fixed_review=self.policy.eligible
        self.policy.eligible=self.allocate

    def plan(self,h,left):
        self.clock=left
        return super().plan(h,left)

    def allocate(self,h,draft):
        if draft["name"] not in WRITES or not admissible(h,draft):
            return self.fixed_review(h,draft)
        q=confidence(h,draft)
        seconds=self.clock()
        steps=18-sum(r=="agent" for r,x in h)
        direct,review=routes(q,seconds,steps,sum(r=="customer" for r,x in h)>=5,self.exit_model)
        self.note("audit" if review>direct else "reserve",q=q,seconds=seconds,steps=steps,
                  direct=direct,review=review)
        return review>direct


REASONS=("ordered by mistake","no longer needed")


def cancel_menu(h):
    orders=lookup(h)[2]
    text=words(h)
    if len(orders)!=1 or not re.search(r"\bcancel\b",text):
        return None
    number,order=next(iter(orders.items()))
    if order["status"]!="pending" or any(x in text for x in REASONS):
        return None
    if any(a["name"] in WRITES for a,_ in records(h)):
        return None
    if re.search(r"\b(not|except|instead|unless|other|both|orders|don't|never)\b",text):
        return None
    mentioned={"#"+s.upper() for s in re.findall(r"\b(w\d+)\b",text)}
    return number if not mentioned or mentioned=={number} else None


def cancel_choice(number,text):
    s=text.lower().replace("'","").replace('"',"")
    s=re.sub(r"[\s.,!]+"," ",s).strip()
    for r in REASONS:
        if re.fullmatch(r"yes(?: please)?(?: cancel(?: it| order)?)?(?: #?"+
                        re.escape(number[1:].lower())+r")?(?:(?: the)? reason(?: is)?)? "+
                        r+r"(?: please)?",s):
            return action("cancel_pending_order",order_id=number,reason=r)
    return None


class V17(V16):
    menu=None
    offered=False

    def plan(self,h,left):
        if self.menu:
            i,question_sent,number=self.menu
            self.menu=None
            if len(h)==i+2 and h[i]==("agent",question_sent) and h[-1][0]=="customer":
                selected=cancel_choice(number,h[-1][1])
                if selected and admissible(h,selected):
                    self.approved=selected
                    return selected
        number=cancel_menu(h)
        if number and not self.offered:
            q=say("Order "+number+" is pending. I can cancel the entire order for either "
                  "'ordered by mistake' or 'no longer needed' and refund the original payment method. "
                  "Do you authorize cancellation? If so please answer yes with your chosen reason. "
                  "I still need to process it and report the result.")
            self.offered=True
            self.note("menu")
            self.menu=(len(h),q,number)
            return q
        return super().plan(h,left)

    def run(self,h,left):
        self.approved=None
        result=super().run(h,left)
        if self.approved and self.ticket and self.ticket[2]==self.approved:
            self.ticket=None
            self.note("chosen")
            self.note("redeem")
            return self.approved
        return result


def catalogue_repair(h,draft,read):
    """Resolve the new SKU only, keeping the same old item, order and payment."""
    if len(h)<2 or h[-2]!=("agent",read) or h[-1][0]!="tool" or not admissible(h,draft):
        return None
    kw=draft["kwargs"]
    if len(kw["item_ids"])!=1 or read["name"]!="get_product_details":
        return None
    catalog=next((r for a,r in reversed(list(records(h))) if a==read),None)
    if not isinstance(catalog,dict) or catalog.get("product_id")!=read["kwargs"]["product_id"]:
        return None
    order=lookup(h)[2][kw["order_id"]]
    items=[v for v in order["items"] if v["item_id"]==kw["item_ids"][0]]
    if len(items)!=1 or items[0]["product_id"]!=catalog["product_id"]:
        return None
    label=items[0]["name"].lower()
    variants=catalog["variants"]
    for q,x in reversed(h):
        if q!="customer" or label not in x.lower():
            continue
        text=re.split(r"\b(?:i want|make it|make the|change it to|replace it with)\b",x.lower())[-1]
        if re.search(r"\b(no|not|without|except|or|avoid|don't|currently|cancel)\b",text):
            return None
        evidence={}
        for f in items[0]["options"]:
            values={str(v["options"][f]).lower() for v in variants.values() if f in v["options"]}
            match=[v for v in values if re.search(r"(?<![\w.])"+re.escape(v)+r"(?!\w)",text)]
            if len(match)>1:
                return None
            if match:
                evidence[f]=match[0]
        if not evidence:
            return None
        possible=[sku for sku,v in variants.items() if v["available"] and sku not in kw["item_ids"]
                  and all(str(v["options"].get(f,"")).lower()==c for f,c in evidence.items())]
        if len(possible)==1:
            return dict(draft,kwargs=dict(kw,new_item_ids=possible))
        return None
    return None


class V18(V16):
    deferred=None

    def __init__(self,*args):
        super().__init__(*args)
        self.policy.prerequisite=self.probe

    def probe(self,h,draft):
        read=product_gap(h,draft)
        if not read or not admissible(h,draft) or len(draft["kwargs"]["item_ids"])!=1:
            return None
        t=self.clock()
        steps=18-sum(r=="agent" for r,x in h)
        late=sum(r=="customer" for r,x in h)>=5
        direct,review=routes(confidence(h,draft),t,steps,late,self.exit_model)
        # A public catalog query consumes a tool step and avoids another user turn.
        value=routes(.78,t-.25,steps-1,late,self.exit_model)[0]-.01
        if value>max(direct,review):
            self.deferred=(read,draft)
            self.note("catalog",direct=direct,review=review,catalog=value)
            return read
        return None

    def plan(self,h,left):
        if self.deferred:
            read,draft=self.deferred
            self.deferred=None
            candidate=catalogue_repair(h,draft,read)
            if candidate:
                self.note("bound")
                return candidate
            self.note("ambiguous")
        return super().plan(h,left)


def need_identity(h):
    if identity(h) or not h or h[-1][0]!="customer":
        return False
    if len(h)<2 or h[-2][0]!="agent" or h[-2][1]["name"]!="respond":
        return False
    s=h[-2][1]["kwargs"]["content"].lower()
    return "zip" in s and bool(re.search(r"\b(not sure|don't|can't|forgot|not handy|unknown)\b",h[-1][1],re.I))


class V19(V18):
    offered_email=False

    def request_identity(self):
        self.offered_email=True
        self.note("alternate_auth")
        return say("I need to verify your account before looking at any order. "
                   "Can you give me the email address on the account instead?")

    def plan(self,h,left):
        if not self.offered_email and need_identity(h):
            return self.request_identity()
        chosen=super().plan(h,left)
        if not identity(h) and chosen["name"] in ("get_order_details","get_user_details"):
            if not self.offered_email:
                return self.request_identity()
            self.note("auth_block")
            return say("I cannot open orders without verifying the account. "
                       "Could you supply your account email or your full name and ZIP code?")
        return chosen


class NoKeep14(V14):
    keep=False


class NoKeep19(V19):
    keep=False


class NoExit19(V19):
    exit_model=False


def build(arm,tools,wiki,call):
    if arm=="plain":
        return Agent(arm,tools,wiki,call)
    table={"noKeep14":NoKeep14,"noKeep19":NoKeep19,"noExit19":NoExit19,"v19":V19,"v18":V18,"v17":V17,"v16":V16,"v15":V15,"v14":V14,"v13":V13,"v12":V12,"v11":V11,"fixed":Fixed,"v10":V10}
    return table[arm](tools,wiki,call)
