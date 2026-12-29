"""受硬授权门约束的问询、提案与即时执行调度。所有比较臂共享可见信息。"""
import re
from .choice_space import expand
from .choice_value import choose
from .intent_scope import ticket
from .link_follow import Follow
from .link_policy import implicit
from .open_policy import FIELDS
from .open_space import CANCEL, CHANGE, EXCHANGE, RETURN
from .op_policy import say, WRITES
from .pre_steps import Steps


def alternatives(space):
    q = list(space.get("queries", []))
    if q:
        return q
    n, field = len(space["choices"]), space["missing"]
    if not field:
        return []
    prompt = space.get("prompt") or FIELDS.get(field, FIELDS["other"])
    if field == "payment":
        prompt = ("Which payment or refund method should I use? You can specify the original "
                  "payment method or name the method on your account.")
    if field == "reason":
        prompt = "Why do you want to cancel this order? I need the reason before asking for approval."
    if field == "variant" and space.get("focus") and not space.get("prompt"):
        name, keys = space["focus"]
        prompt = f"For the {name}, what would you like for {', '.join(keys)}?"
    # 没有可验证的回答分区时，只能在收到回答后重建，不伪造候选区分能力。
    q.append(dict(kind="field",fields=1,groups=[0]*n,prompt=prompt))
    if field in ("variant","item","operation","payment"):
        op = space.get("operation")
        detail = ("name each item with its full new specifications, including unchanged values"
                  if op in (CHANGE, EXCHANGE) else "list all the items you want returned"
                  if op==RETURN else "describe the request and your reason")
        suffix = "" if op == CANCEL else " Also specify the payment or refund method."
        q.append(dict(kind="joint",fields=3,groups=[0]*n,
                      prompt=f"Before any approval, please {detail}.{suffix}"))
    return q


class Policy(Steps):
    def __init__(self,arm,*args):
        if arm not in ("fixed44","blind44","freeze44","v44"):
            raise ValueError(arm)
        super().__init__("v42",*args)
        self.rule=arm
        self.limit=18
        self.current=None
        if arm=="freeze44":
            self.variant="freeze37"

    def plan(self,h,prior):
        s=super().plan(h,prior)
        z=expand(h,prior,self.oid,s)
        if z.get("profiles"):
            self.note("projection44",index=len(h),width=z["width"],eligible=len(z["choices"]),
                      gaps=sum(v=="unknown" for x in z["profiles"] for v in x.values()))
        if len(z["choices"])==1 and not z["missing"] and implicit(h,z["choices"][0]):
            z=dict(z,missing="payment",queries=[],suggestible=False,prompt=None)
        self.current=z
        return z

    def _select(self,h,left,ready):
        s=self.current
        plans=s["choices"]
        n=len(plans)
        if (not self.oid or s.get("blocked") or s.get("oid")!=self.oid or
                any(a["kwargs"].get("order_id")!=self.oid or not ticket(h,a) for a in plans)):
            return self.pause()
        slots=self.limit-len(h)//2
        turns=[x.lower() for r,x in h if r=="customer"]
        risk=bool(re.search(r"\b(?:maybe|probably|not sure|unsure|might|i think|either|perhaps)\b",
                            turns[-1]))
        pressure=len(turns)>=5 or bool(re.search(
            r"\b(?:quickly|in a hurry|right away|have to go|soon)\b", turns[-1]))
        q=alternatives(s)
        if ready and risk and not self.expired:
            q.append(dict(kind="check",fields=1,groups=[0],
                          prompt="What exact change and conditions do you want? Please restate the details before I prepare a proposal."))
        q=[x for x in q if x["prompt"] not in self.asked and
           not any(r=="agent" and a==say(x["prompt"]) for r,a in h)] if len(self.asked)<3 else []
        seconds=left()
        # 仅有一个可试签方案、各件都有正向目标且不含硬性缺口时允许直接披露待审规格。
        maybe=bool(not ready and n==1 and s.get("suggestible") and s["missing"]=="variant"
                   and not self.expired and not risk and not implicit(h,plans[0]))
        selected=choose(n,q,slots,seconds,ready=ready,tentative=maybe,revise=bool(self.expired),
                        pressure=pressure,uncertain=risk,regime=self.rule)
        self.note("decision44",index=len(h),slots=slots,seconds=seconds,n=n,
                  ready=ready,tentative=maybe,**selected)
        mode=selected["action"]
        if mode=="pause":
            return self.pause()
        if mode in ("field","joint","check"):
            prompt=q[selected["index_q"]]["prompt"]
            self.waiting=len(h)
            self.asked.add(prompt)
            self.note("open_ask",index=len(h),field=s["missing"] or "check")
            return say(prompt)
        if not (ready or maybe) or slots<3 or left()<2.:
            return self.block_time(h,"ask")
        self.form={"offer":"choice_status","fast":"choice_fast","renew":"choice_revised"}[mode]
        self.note("confirm_mode",index=len(h),mode=mode)
        return Follow.finalize(self,h,left,plans[0])

    def finalize(self,h,left,a):
        if a["name"] not in WRITES:
            return Follow.finalize(self,h,left,a)
        if not self.current or self.current["choices"]!=[a] or self.current["missing"]:
            return self.pause()
        return self._select(h,left,True)

    def clarify(self,h,left,field,choices):
        if not self.current or not field or self.current.get("blocked"):
            return self.pause()
        return self._select(h,left,False)

    def run(self,h,left):
        self.current=None
        if self.ticket and self.limit-len(h)//2<2:
            return self.block_time(h,"execute")
        return super().run(h,left)
