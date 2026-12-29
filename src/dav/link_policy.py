"""确认须在可执行窗口内。只允许兑换当前披露，补证不产生许可。"""
from .intent_scope import valid, ticket
from .link_semantic import semantic
from .open_joint import Joint
from .open_space import build_space, PM, EXCHANGE, CHANGE
from .op_policy import WRITES, records
from .tx_policy import key

ARMS = {"form39","brief39","full39","now39","freeze39","v39"}


def reserve(h, seconds, stage):
    # 一次 agent 发问 + 一次派发 + 一次回执。秒数为预设最低余量，不是耗时保证。
    minimum, slots = {"ask":(2.,3),"execute":(.25,2),"preference":(5.,4)}[stage]
    return seconds>=minimum and 18-len(h)//2>=slots


def implicit(h,a):
    """多件共用支付、或可选渠道不唯一时，优先问清正向扣款来源。"""
    if a["name"] not in (EXCHANGE,CHANGE):
        return False
    if any(r=="customer" and PM.search(s.lower()) for r,s in h):
        return False
    from .op_policy import account
    if len(a["kwargs"]["item_ids"])==1 and len(account(h).get("payment_methods",{}))<2:
        return False
    t = ticket(h,a)
    return bool(t and "charge USD " in t["ask"]["kwargs"]["content"])


class Link(Joint):
    def __init__(self,arm,*args):
        super().__init__("freeze38" if arm=="freeze39" else "v38",*args)
        self.link_arm=arm
        self.form = {"brief39":"brief","full39":"full"}.get(arm,"dispatch")
        self.brief = self.form!="full"

    def plan(self,h,prior):
        if self.link_arm=="form39":
            return super().plan(h,prior)
        s=semantic(h,prior) or build_space(h,prior)
        self.focus=False if s.get("blocked") else s.get("focus")
        return s

    def block_time(self,h,stage):
        if self.ticket:
            self.note("invalidated",index=len(h))
        self.ticket=self.waiting=self.pending=self.expired=None
        self.note("out_of_window",index=len(h),stage=stage)
        return self.pause()

    def finalize(self,h,left,a):
        if self.link_arm!="form39" and a["name"] in WRITES:
            if not reserve(h,left(),"ask"):
                return self.block_time(h,"ask")
            # 只在已有明确商品组合时询问隐含的扣款来源。后续仍重解并正式披露。
            if (self.link_arm!="now39" and not self.expired and "payment" not in self.asked
                    and len(self.asked)<3 and reserve(h,left(),"preference")
                    and implicit(h,a) and any(x["kind"]=="space" and x["index"]==len(h)
                        and x["choices"]==[a] for x in self.trace)):
                extra=self.clarify(h,left,"payment",[a])
                if extra:
                    self.note("preference_before_issue",index=len(h))
                    return extra
        return super().finalize(h,left,a)

    def run(self,h,left):
        old=self.ticket
        if old and self.link_arm!="form39" and not reserve(h,left(),"execute"):
            return self.block_time(h,"execute")
        a=super().run(h,left)
        if a["name"] not in WRITES or self.link_arm=="form39":
            return a
        # 兑换在当前轮内完成，不能再调用模型或补读后沿用旧批准。
        if not (old and self.ticket is None and valid(h,old) and key(a)==key(old["action"])
                and not any(b["name"] in WRITES for b,_ in records(h))):
            self.note("invalid_dispatch",index=len(h))
            return self.pause()
        if not reserve(h,left(),"execute"):
            self.note("release_expired",index=len(h))
            return self.block_time(h,"execute")
        self.note("dispatch",index=len(h),issued=old["index"],version=old["scope"])
        return a


def make(arm,*args):
    if arm not in ARMS:
        raise ValueError(arm)
    return Link(arm,*args)
