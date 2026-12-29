"""公开对话上搜索能实际发出的澄清、披露和重签动作。"""
import re

from .choice_frontier import decide
from .choice_ground import ground, CARD
from .choice_policy import Policy, alternatives
from .choice_refund import ground_refund
from .choice_revision import reask, amend
from .intent_guard import withdrawal
from .intent_scope import ticket
from .link_follow import Follow
from .link_policy import implicit
from .open_space import CANCEL, RETURN, CHANGE, EXCHANGE, PM
from .op_policy import say, WRITES, lookup, account
from .tx_policy import key


def charge_gap(h,a):
    if implicit(h,a):
        return True
    if a["name"] not in (CHANGE,EXCHANGE):
        return False
    # 商品存储介质不是付款选择。票据和原始对话不作替换。
    if any(r=="customer" and PM.search(CARD.sub(" ",x.lower())) for r,x in h):
        return False
    if len(a["kwargs"]["item_ids"])<2 and len(account(h).get("payment_methods",{}))<2:
        return False
    t=ticket(h,a)
    return bool(t and "charge USD " in t["ask"]["kwargs"]["content"])


def restatement(h,oid,space):
    """仅询问非许可性信息。既有否定、条件、冲突或其它订单不被抹去。"""
    if not oid or space.get("oid") not in (None,oid) or oid not in lookup(h)[2]:
        return None
    turns=[x.lower().replace("’","'") for r,x in h if r=="customer"]
    if any(withdrawal(s) or re.search(
        r"\b(?:never|don't|do not|decline|refuse|unless|except|without paying|"
        r"if (?:the (?:price|cost)|it costs)|no thanks|not now|not yet)\b|^no\b",s)
           for s in turns):
        return None
    ids={"#"+x.upper() for s in turns for x in re.findall(r"\b(w\d+)\b",s)}
    if ids and ids!={oid}:
        return None
    op=space.get("operation")
    what={CANCEL:"whether to cancel the entire order, and the reason",
          RETURN:"the exact items to return and where the refund should go",
          CHANGE:"each item with its new specifications and the payment method for any difference",
          EXCHANGE:"each item with its replacement specifications and payment method for any difference"}
    wanted=what.get(op,"the exact change, the items involved and any conditions")
    return ("I haven't submitted anything. To clear up the details for "+oid+
            ", please restate "+wanted+". Please include any limits that matter to you.")


class Context(Policy):
    def __init__(self,arm,*args):
        if arm not in ("fixed45","once45","freeze45","v45"):
            raise ValueError(arm)
        super().__init__("v44",*args)
        self.rule=arm
        self.repeated=False
        self.restated=False
        if arm=="freeze45":
            self.variant="freeze37"

    def memory(self):
        return super().memory()+[self.repeated,self.restated]

    def duplicate(self,h,a):
        if (self.expired and key(a)==key(self.expired["action"])):
            return (self.rule in ("once45","freeze45") or self.repeated
                    or self.exposures()>=6 or not reask(h,self.expired,a))
        return super().duplicate(h,a)

    def plan(self,h,prior):
        updated=amend(h,self.expired) if prior else None
        if prior and reask(h,self.expired,prior):
            updated=prior
        if updated and updated["kwargs"]["order_id"]==self.oid:
            z=dict(choices=[updated],oid=self.oid,missing=None,read=None,operation=updated["name"])
            self.note("scope45",index=len(h),change=updated!=prior)
        else:
            s=super().plan(h,prior)
            z=ground_refund(h,prior,self.oid,s)
            if (z.get("operation") in (CHANGE,EXCHANGE,None)
                    and (not z["choices"] or z.get("missing")=="variant" or z.get("blocked"))):
                g=ground(h,prior,self.oid,z)
                if g.get("read") or g.get("choices") or not g.get("blocked"):
                    z=g
            if z!=s:
                self.note("restored45",index=len(h),read=bool(z.get("read")),n=len(z["choices"]))
        if len(z["choices"])==1 and not z.get("missing") and charge_gap(h,z["choices"][0]):
            z=dict(z,missing="payment",queries=[],suggestible=False,prompt=None)
        self.current=z
        return z

    def clarify(self,h,left,field,choices):
        if not self.current:
            return self.pause()
        return self._select(h,left,False)

    def form_for(self,mode,verbose):
        return "review_"+mode

    def _select(self,h,left,ready):
        s=self.current
        plans=s["choices"]
        n=len(plans)
        if (not self.oid or s.get("oid") not in (None,self.oid) or
                any(a["kwargs"].get("order_id")!=self.oid or not ticket(h,a) for a in plans)):
            return self.pause()
        slots=self.limit-len(h)//2
        turns=[x.lower() for r,x in h if r=="customer"]
        unsure=bool(re.search(r"\b(?:maybe|probably|not sure|unsure|might|i think|either|perhaps)\b",
                              turns[-1]))
        hurry=len(turns)>=5 or bool(re.search(
            r"\b(?:quickly|in a hurry|right away|have to go|soon)\b",turns[-1]))
        verbose=max(len(t.split()) for t in turns)>=28
        maybe=bool(not ready and n==1 and s.get("suggestible") and s["missing"]=="variant"
                   and not self.expired and not unsure and not charge_gap(h,plans[0]))
        stage="ready" if ready else "propose" if maybe else "open"
        if s.get("blocked") or s.get("oid")!=self.oid:
            stage="blocked"
        elif ready or maybe:
            if self.duplicate(h,plans[0]):
                self.note("unavailable45",index=len(h),reason="duplicate")
                stage="blocked"
            elif self.expired:
                stage="retry" if key(plans[0])==key(self.expired["action"]) else "renew"
        questions=[] if stage=="blocked" else alternatives(s)
        if stage=="ready" and unsure:
            questions.append(dict(kind="check",fields=1,groups=[0],
                prompt="Before I prepare a proposal, what exact change and conditions should I use?"))
        questions=[q for q in questions if q["prompt"] not in self.asked
                   and not any(r=="agent" and a==say(q["prompt"]) for r,a in h)] if len(self.asked)<3 else []
        if (not self.expired and not n and not self.restated and not questions
                and len(self.asked)<3 and stage in ("blocked","open")):
            prompt=restatement(h,self.oid,s)
            if prompt:
                stage="open"
                questions=[dict(kind="check",fields=1,groups=[],prompt=prompt)]
        seconds=left()
        selected=decide(n,questions,slots,seconds,stage=stage,uncertain=unsure,
                        verbose=verbose,pressure=hurry,retry=not self.repeated,
                        fixed=self.rule=="fixed45")
        self.note("decision44",index=len(h),slots=slots,seconds=seconds,n=n,
                  ready=ready,tentative=maybe,**selected)
        mode=selected["action"]
        if mode=="pause":
            return self.pause()
        if mode in ("field","joint","check"):
            if questions[selected["index_q"]].get("reduced"):
                self.note("reduced46",index=len(h))
            prompt=questions[selected["index_q"]]["prompt"]
            self.waiting=len(h)
            self.asked.add(prompt)
            if mode=="check":
                self.restated=True
            self.note("open_ask",index=len(h),field=s["missing"] or "check")
            return say(prompt)
        if not (ready or maybe) or slots<3 or left()<2.:
            return self.block_time(h,"ask")
        self.form=self.form_for(mode,verbose)
        self.note("confirm_mode",index=len(h),mode=mode)
        a=Follow.finalize(self,h,left,plans[0])
        if mode=="retry" and self.ticket:
            self.repeated=True
        return a
