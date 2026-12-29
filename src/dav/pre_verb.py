"""仅对当前提案、相邻且完整肯定的执行指令作窄扩展。"""
import re
from .link_follow import Follow
from .op_policy import WRITES
from .pre_policy import choose
from .pre_steps import Steps


VERBS = {
    "cancel_pending_order": r"(?:cancel (?:the|my|this) order|submit (?:the|my|this) cancellation(?: request)?)",
    "modify_pending_order_items": r"(?:submit (?:the|my|these) (?:changes|modifications)|"
                                  r"(?:make|apply) (?:the|these) changes|modify (?:the|my|this) order)",
    "return_delivered_order_items": r"(?:submit|process|request) (?:the|my|this) return(?: request)?",
    "exchange_delivered_order_items": r"(?:submit|process|request) (?:the|my|this) exchange(?: request)?",
}


def imperative(reply, name):
    if not isinstance(reply,str) or name not in VERBS:
        return False
    s=" ".join(reply.strip().lower().replace("’","'").split())
    return bool(re.fullmatch(
        r"yes[,.!]?\s+(?:(?:that's correct|that is correct|that looks right)[,.!]?\s+)?"
        r"(?:please )?(?:go ahead and )?"+VERBS[name]+r"[.!]?",s))


class Verb(Steps):
    def __init__(self,*args):
        super().__init__("v42",*args)

    def finalize(self,h,left,a):
        if a["name"] not in WRITES:
            return super().finalize(h,left,a)
        mode=choose(h,a,left(),self.expired is not None)
        mode="status" if mode=="verify" else mode
        self.form="verb_"+mode
        self.note("confirm_mode",index=len(h),mode=mode)
        return Follow.finalize(self,h,left,a)
